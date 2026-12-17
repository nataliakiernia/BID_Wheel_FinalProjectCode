"""Measure a guided wheel drop from a side-view video with colored markers."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, median, stdev

import cv2

COLORS = {
    "chassis": ((158, 90, 145), (174, 255, 255)),  # bright pink tape
    "upper": ((88, 100, 45), (114, 255, 255)),      # blue
    "lower": ((37, 95, 35), (70, 255, 255)),       # green
}


def ruler_pixels(frame):
    height, width = frame.shape[:2]
    scale = min(1, 1100 / width, 730 / height)
    preview = cv2.resize(frame, (int(width * scale), int(height * scale)))
    points = []
    window = "Click two ruler ticks, then Enter (R resets)"
    cv2.namedWindow(window)

    def click(event, x, y, flags, data):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((x, y))

    cv2.setMouseCallback(window, click)
    try:
        while True:
            display = preview.copy()
            for point in points:
                cv2.circle(display, point, 5, (0, 0, 255), -1)
            cv2.imshow(window, display)
            key = cv2.waitKey(30) & 255
            if key in (10, 13) and len(points) == 2:
                distance = math.dist(*points) / scale
                if distance > 0:
                    return distance
            if key == ord("r"):
                points.clear()
            if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise ValueError("Ruler calibration canceled.")
    finally:
        cv2.destroyAllWindows()


def marker(hsv, limits):
    mask = cv2.inRange(hsv, *limits)
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    index = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    if stats[index, cv2.CC_STAT_AREA] < 8:
        return None
    return tuple(map(float, centers[index]))

def marker_in_strip(hsv, limits, strip):
    left, right = strip
    width = hsv.shape[1]
    x0, x1 = int(left * width), math.ceil(right * width)
    point = marker(hsv[:, x0:x1], limits)
    return (point[0] + x0, point[1]) if point is not None else None


def tread_pair(hsv, settings):
    """Find green in the wheel's path, then blue in a small box above green."""
    left, right, min_gap, max_gap = settings
    width = hsv.shape[1]
    x0, x1 = int(left * width), math.ceil(right * width)
    green = marker(hsv[:, x0:x1], COLORS["lower"])
    if green is None:
        return {"upper": None, "lower": None}

    gx, gy = green[0] + x0, green[1]
    half_width = max(8, round(0.024 * width))
    blue_x = max(x0, round(gx) - half_width)
    blue_right = min(x1, round(gx) + half_width + 1)
    blue_y = max(0, round(gy - max_gap))
    blue_bottom = max(0, round(gy - min_gap))
    blue = marker(hsv[blue_y:blue_bottom, blue_x:blue_right], COLORS["upper"]) if blue_bottom > blue_y else None
    return {"upper": (blue[0] + blue_x, blue[1] + blue_y) if blue is not None else None,
            "lower": (gx, gy)}


def height_between_frames(tracks, reference, raised, tolerance, tread_mode):
    heights = {}
    for name, trace in tracks.items():
        if trace[reference] is not None and trace[raised] is not None:
            heights[name] = trace[reference] - trace[raised]
            print(f"{MARKER_LABELS[name]}: height at frame {raised} above frame {reference} "
                  f"= {heights[name]:.2f} mm")
    pair = ("upper", "lower") if tread_mode else ("chassis", "upper")
    if all(name in heights for name in pair):
        gap = abs(heights[pair[0]] - heights[pair[1]])
        status = "within" if gap <= tolerance else "outside"
        print(f"Two-dot height check: {gap:.2f} mm difference ({status} {tolerance:g} mm tolerance).")
        if tread_mode:
            print("This compares the blue and green markers. Interpret each trace using its mounting location.")
    else:
        print("Two-dot height check unavailable: both markers must be visible in both selected frames.")

MARKER_LABELS = {"chassis": "pink chassis", "upper": "blue rim-side", "lower": "green tread-side"}
BATCH_REQUIRED = ("design", "trial", "video", "ruler_mm", "ruler_pixels",
                  "contact_frame", "rest_frame", "first_rebound_frame")
COMPARISON_METRICS = {
    "first_rebound_mm": "First rebound (mm)",
    "second_rebound_mm": "Second rebound (mm)",
    "settling_s": "Settling time (s)",
    "imu_peak_m_s2": "IMU peak acceleration (m/s²)",
}
SUMMARY_METRICS = (*COMPARISON_METRICS, "rebound_reduction_pct")


def second_peak_frame(blue, green, first_peak, rest, excursion_mm):
    """Find the next bounce with a resolved trough, rise, and fall."""
    trough = blue[first_peak]
    if trough is None or green[first_peak] is None:
        return None
    peak = None
    for frame in range(first_peak + 1, rest + 1):
        height = blue[frame]
        if height is None or green[frame] is None:
            return None
        if peak is None:
            trough = min(trough, height)
            if (blue[first_peak] - trough >= excursion_mm and height > excursion_mm
                    and height - trough >= excursion_mm):
                peak = frame
        elif height > blue[peak]:
            peak = frame
        elif blue[peak] - height >= excursion_mm:
            return peak
    return None


def settled_frame(blue, green, contact, fps, tolerance, hold_seconds):
    required_intervals = math.ceil(hold_seconds * fps)
    start = None
    for frame in range(contact, len(blue)):
        readings = (blue[frame], green[frame])
        if any(value is None or abs(value) > tolerance for value in readings):
            start = None
            continue
        if start is None:
            start = frame
        if frame - start >= required_intervals:
            return start
    return None


def rebound_report(args, stem, heights, fps, plotter):
    contact = args.contact_frame
    rest, first = args.height_frames
    blue, green = heights["upper"], heights["lower"]
    second = args.second_rebound_frame
    if second is None:
        second = second_peak_frame(blue, green, first, rest, args.settling_mm)
    if second is None or blue[second] is None or green[second] is None:
        print("Second rebound unavailable. Check the two markers or specify --second-rebound-frame.")
        second = None
    else:
        print(f"Second rebound (frame {second}): blue {blue[second]:.2f} mm, "
              f"green {green[second]:.2f} mm above rest.")
        if abs(blue[second] - green[second]) > args.agreement_mm:
            print("The markers disagree at the second rebound. Verify the frame in the preview.")
        if blue[first] is not None and blue[first] > 0:
            reduction = 100 * (1 - blue[second] / blue[first])
            print(f"Rebound height reduction (blue): {reduction:.1f}% from first to second peak.")

    settled = settled_frame(blue, green, contact, fps, args.settling_mm, args.settling_hold)
    if settled is None:
        print("Settling time unavailable. Both markers must be tracked within the band for the full hold time.")
    else:
        print(f"Settling time: {(settled - contact) / fps:.3f} s (frame {settled}; "
              f"both markers within ±{args.settling_mm:g} mm for {args.settling_hold:g} s).")

    frames = range(contact, len(blue))
    seconds = [(frame - contact) / fps for frame in frames]
    events = {contact: "Contact", first: "First rebound", rest: "Rest reference"}
    if second is not None:
        events[second] = "Second rebound"
    if settled is not None:
        events[settled] = "Settled"
    data_path = Path(f"{stem}_rebound.csv")
    with data_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["Time from first contact (s)", "Blue height above rest (mm)",
                         "Green height above rest (mm)", "Pink height above rest (mm)", "Frame", "Event"])
        for frame, elapsed in zip(frames, seconds):
            writer.writerow([elapsed, blue[frame], green[frame], heights["chassis"][frame],
                             frame, events.get(frame, "")])
    print(f"Saved {data_path}")
    if plotter is not None:
        plot_path = Path(f"{stem}_rebound.png")
        figure, ax = plotter.subplots(figsize=(8, 4.5), layout="constrained")
        ax.axhspan(-args.settling_mm, args.settling_mm, color="0.91", label="Settling band")
        ax.plot(seconds, blue[contact:], color="#1765a5", label="Blue rim-side marker")
        ax.plot(seconds, green[contact:], color="#258056", linestyle="--", label="Green tread marker")
        for frame, label in ((first, "1st peak"), (second, "2nd peak"), (settled, "Settled")):
            if frame is not None and blue[frame] is not None:
                point = ((frame - contact) / fps, blue[frame])
                ax.scatter(*point, color="#202428", zorder=3)
                ax.annotate(label, point, xytext=(6, 8), textcoords="offset points", fontsize=9)
        ax.set(xlabel="Time from first contact (s)", ylabel="Height above rest (mm)",
               title=f"Wheel rebound — {stem.name}")
        ax.margins(y=0.13)
        ax.grid(axis="y", alpha=0.22)
        ax.legend(loc="upper right", frameon=False)
        figure.savefig(plot_path, dpi=300)
        plotter.close(figure)
        print(f"Saved {plot_path}")
    return first, second, settled


def displacement_summary(displacements, contact, impact_end, rebound_end, tolerance):
    usable = {}
    for name, trace in displacements.items():
        landing = trace[contact:rebound_end + 1]
        if len(landing) != rebound_end - contact + 1 or any(y is None for y in landing):
            print(f"{MARKER_LABELS[name]}: incomplete tracking around landing.")
            continue

        bottom = max(range(impact_end - contact + 1), key=landing.__getitem__)
        down = landing[bottom]
        print(f"{MARKER_LABELS[name]}: maximum downward travel from contact = {down:.2f} mm")
        if bottom == impact_end - contact:
            print("  Rebound not reported: the lowest point is at the end of the impact window.")
        else:
            rise = max(0, down - min(landing[bottom + 1:]))
            print(f"  Maximum upward rebound from the lowest point = {rise:.2f} mm")
        usable[name] = landing

    if "chassis" in usable and "upper" in usable:
        difference = max(abs(pink - blue) for pink, blue in zip(usable["chassis"], usable["upper"]))
        status = "agree" if difference <= tolerance else "differ"
        print(f"Rigid-marker check (pink vs blue): {status}, max difference {difference:.2f} mm "
              f"(tolerance {tolerance:g} mm). This check assumes blue was fixed to the rigid rim.")
    else:
        print("Rigid-marker check unavailable: complete pink and blue tracks are needed.")

    reference = "chassis" if "chassis" in usable else "upper"
    if reference in usable and "lower" in usable:
        difference = max(abs(rigid - green) for rigid, green in zip(usable[reference], usable["lower"]))
        print(f"Green vs {MARKER_LABELS[reference]}: max difference {difference:.2f} mm. "
              "Tread deformation can contribute to this difference.")


def batch_trial(args, row):
    missing = [field for field in BATCH_REQUIRED if not row.get(field)]
    if missing:
        raise ValueError(f"Missing values for {', '.join(missing)}.")
    video = (args.batch.parent / row["video"]).resolve()
    if not video.is_file():
        raise ValueError(f"Video does not exist: {video}")
    contact, rest, first = (int(row[k]) for k in ("contact_frame", "rest_frame", "first_rebound_frame"))
    if not 3 <= contact <= first < rest:
        raise ValueError("Expected contact frame (3 or later), first rebound, then rest.")
    solid = row.get("solid", "").lower()
    if solid not in ("", "0", "1", "no", "yes", "false", "true"):
        raise ValueError("Use yes or no in the solid column.")
    imu_peak = float(row["imu_peak_m_s2"]) if row.get("imu_peak_m_s2") else None
    if imu_peak is not None and (not math.isfinite(imu_peak) or imu_peak < 0):
        raise ValueError("imu_peak_m_s2 must be a finite, nonnegative peak magnitude.")
    settings = dict(vars(args))
    settings.update(
        video=video,
        ruler_mm=float(row["ruler_mm"]),
        ruler_pixels=float(row["ruler_pixels"]),
        contact_frame=contact,
        height_frames=(rest, first),
        second_rebound_frame=int(row["second_rebound_frame"]) if row.get("second_rebound_frame") else None,
        tread_pair=tuple(map(float, row.get("tread_pair", "").split())) or None,
        pink_strip=tuple(map(float, row.get("pink_strip", "").split())) or None,
        fps=float(row["fps"]) if row.get("fps") else None,
        solid=solid in ("1", "yes", "true"),
        plot=False,
    )
    if settings["tread_pair"] and len(settings["tread_pair"]) != 4:
        raise ValueError("tread_pair needs four space-separated numbers.")
    if settings["pink_strip"] and len(settings["pink_strip"]) != 2:
        raise ValueError("pink_strip needs two space-separated numbers.")
    return argparse.Namespace(**settings), imu_peak


def write_batch_table(path, fields, records):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved {path}")


def comparison_plot(plotter, path, data):
    panels = [(key, label) for key, label in COMPARISON_METRICS.items()
              if any(metrics[key] for metrics in data.values())]
    if not panels:
        print("Comparison plot unavailable: no usable measurements.")
        return
    fig, axes = plotter.subplots(math.ceil(len(panels) / 2), 2, squeeze=False,
                                 figsize=(max(9, 1.65 * len(data)), 3.6 * math.ceil(len(panels) / 2)),
                                 layout="constrained")
    for ax in axes.flat:
        ax.set_visible(False)
    for ax, (metric, label) in zip(axes.flat, panels):
        ax.set_visible(True)
        tick_labels = []
        for index, (design, metrics) in enumerate(data.items()):
            values = metrics[metric]
            tick_labels.append(f"{design}\n(n={len(values)})")
            if not values:
                continue
            offsets = [0.14 * (i - (len(values) - 1) / 2) / max(1, (len(values) - 1) / 2)
                       for i in range(len(values))]
            ax.scatter([index + offset for offset in offsets], values, color="#36839f", alpha=0.8)
            if len(values) > 1:
                ax.errorbar(index, mean(values), yerr=stdev(values), fmt="D", markersize=4,
                            color="#22394d", capsize=4)
        ax.set_ylabel(label)
        ax.set_xticks(range(len(data)), tick_labels, rotation=20 if len(data) > 4 else 0)
        ax.set_xlim(-0.45, len(data) - 0.55)
        ax.grid(axis="y", alpha=0.22)
    fig.suptitle("Wheel drop-test comparison\nDots show trials · Diamonds and bars show mean ± sample SD")
    fig.savefig(path, dpi=300)
    plotter.close(fig)
    print(f"Saved {path}")


def run_batch(args, parser, plotter):
    try:
        with args.batch.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if not set(BATCH_REQUIRED).issubset(reader.fieldnames or []):
                parser.error(f"Batch CSV requires columns: {', '.join(BATCH_REQUIRED)}")
            entries = [(reader.line_num, {k: (v or "").strip() for k, v in row.items() if k is not None})
                       for row in reader]
    except (OSError, csv.Error) as error:
        parser.error(str(error))
    trials, designs = [], {}
    seen_trials, seen_stems = set(), set()
    failures = 0
    for line, row in entries:
        if not any(row.values()):
            continue
        design, trial, video = (row.get(k, "") for k in ("design", "trial", "video"))
        result = {"design": design, "trial": trial, "video": video}
        try:
            settings, imu_peak = batch_trial(args, row)
            stem = settings.video.with_suffix("")
            if (design, trial) in seen_trials or stem in seen_stems:
                raise ValueError("Duplicate design/trial or video output path.")
            seen_trials.add((design, trial))
            seen_stems.add(stem)
            print(f"\n{design}, trial {trial} — {settings.video.name}", flush=True)
            result.update(analyze_video(settings, None))
            result["imu_peak_m_s2"] = imu_peak
            missing = [COMPARISON_METRICS[key] for key in ("first_rebound_mm", "second_rebound_mm", "settling_s")
                       if result[key] is None]
            result["status"] = f"Review: {', '.join(missing)} unavailable" if missing else "OK"
        except (OSError, ValueError, cv2.error) as error:
            result["status"] = f"Error on CSV row {line}: {error}"
            print(result["status"])
            failures += 1
        if design:
            valid = designs.setdefault(design, {key: [] for key in SUMMARY_METRICS})
            for key in SUMMARY_METRICS:
                if result.get(key) is not None:
                    valid[key].append(result[key])
        trials.append(result)
    if not trials:
        parser.error("The batch CSV has no trial rows.")

    summaries = []
    for design, values_by_metric in designs.items():
        summary = {"design": design}
        for key, values in values_by_metric.items():
            summary[f"{key}_n"] = len(values)
            summary[f"{key}_mean"] = mean(values) if values else None
            summary[f"{key}_sd"] = stdev(values) if len(values) > 1 else None
        summaries.append(summary)
    stem = args.batch.with_suffix("")
    write_batch_table(Path(f"{stem}_trial_metrics.csv"),
                      ("design", "trial", "video", *SUMMARY_METRICS, "status"), trials)
    write_batch_table(Path(f"{stem}_design_summary.csv"),
                      ("design", *(f"{key}_{stat}" for key in SUMMARY_METRICS for stat in ("n", "mean", "sd"))),
                      summaries)
    if plotter is not None:
        comparison_plot(plotter, Path(f"{stem}_comparison.png"), designs)
    if failures:
        print(f"{failures} trial row(s) failed. Check the status column. Other results were saved.")
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("video", type=Path, nargs="?")
    inputs.add_argument("--batch", type=Path, help="Run trials listed in a CSV manifest.")
    parser.add_argument("--ruler-mm", type=float)
    parser.add_argument("--ruler-pixels", type=float, help="Use a measured pixel span instead of clicking.")
    parser.add_argument("--fps", type=float, help="Override the file FPS only if frames are preserved at a different playback rate.")
    parser.add_argument("--contact-frame", type=int, help="Zero-based frame of first contact. Omit for a preview and full trace.")
    parser.add_argument("--impact-seconds", type=float, default=0.15)
    parser.add_argument("--rebound-seconds", type=float, default=0.5)
    parser.add_argument("--solid", action="store_true", help="Skip pocket compression on solid TPU. Still track all present dots.")
    parser.add_argument("--agreement-mm", type=float, default=2.0,
                        help="Diagnostic tolerance for pink vs blue displacement (default 2 mm).")
    parser.add_argument("--tread-pair", type=float, nargs=4,
                        metavar=("LEFT", "RIGHT", "MIN_GAP", "MAX_GAP"),
                        help="Track blue/green in a vertical strip. LEFT/RIGHT are image-width fractions; gaps are pixels.")
    parser.add_argument("--height-frames", type=int, nargs=2, metavar=("REFERENCE", "RAISED"),
                        help="Compare marker heights between two clearly visible zero-based frames.")
    parser.add_argument("--second-rebound-frame", type=int, help="Override the detected second peak frame.")
    parser.add_argument("--settling-mm", type=float, default=2.0, help="Half-width of the settling band in mm.")
    parser.add_argument("--settling-hold", type=float, default=0.5, help="Seconds both dots must stay in the band.")
    parser.add_argument("--pink-strip", type=float, nargs=2, metavar=("LEFT", "RIGHT"),
                        help="Track pink within these image-width fractions, including in tread-pair mode.")
    parser.add_argument("--plot", action="store_true",
                        help="Save a rebound PNG for one video or a comparison PNG in batch mode (requires matplotlib).")
    args = parser.parse_args()
    if any(not math.isfinite(x) or x <= 0 for x in (args.settling_mm, args.settling_hold)):
        parser.error("Settling band and hold time must be finite and positive.")
    plotter = None
    if args.plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plotter
        except ImportError:
            parser.error("--plot requires matplotlib. Install it with: python -m pip install matplotlib")
    if args.batch:
        per_trial = (args.ruler_mm, args.ruler_pixels, args.fps, args.contact_frame, args.height_frames,
                     args.second_rebound_frame, args.tread_pair, args.pink_strip)
        if args.solid or any(value is not None for value in per_trial):
            parser.error("Put per-trial calibration, frames, and marker settings in the batch CSV.")
        return run_batch(args, parser, plotter)
    if args.ruler_mm is None:
        parser.error("--ruler-mm is required for a single video.")
    try:
        analyze_video(args, plotter)
    except (ValueError, cv2.error) as error:
        parser.error(str(error))
    return 0


def analyze_video(args, plotter):
    if args.tread_pair:
        left, right, min_gap, max_gap = args.tread_pair
        if not (0 <= left < right <= 1 and 0 < min_gap < max_gap):
            raise ValueError("Use ordered width fractions from 0 to 1 and positive, ordered pixel gaps.")
    if args.pink_strip and not (0 <= args.pink_strip[0] < args.pink_strip[1] <= 1):
        raise ValueError("--pink-strip requires ordered width fractions from 0 to 1.")
    report_requested = args.contact_frame is not None and args.height_frames is not None
    if (args.plot or args.second_rebound_frame is not None) and not report_requested:
        raise ValueError("--plot and --second-rebound-frame require --contact-frame and --height-frames.")

    capture = cv2.VideoCapture(str(args.video))
    ok, frame = capture.read()
    if not ok:
        capture.release()
        raise ValueError("Could not open the video. Check the filename or try H.264 MP4 encoding.")
    fps = args.fps if args.fps is not None else capture.get(cv2.CAP_PROP_FPS)
    try:
        if any(not math.isfinite(x) or x <= 0
               for x in (fps, args.ruler_mm, args.impact_seconds, args.rebound_seconds)):
            raise ValueError("FPS, ruler distance, and analysis windows must be finite and positive.")
        if (args.rebound_seconds <= args.impact_seconds or not math.isfinite(args.agreement_mm)
                or args.agreement_mm < 0):
            raise ValueError("The rebound window must be longer than the impact window and tolerance must be nonnegative.")
        pixel_span = ruler_pixels(frame) if args.ruler_pixels is None else args.ruler_pixels
        if not math.isfinite(pixel_span) or pixel_span <= 0:
            raise ValueError("Ruler pixel span must be finite and positive.")
    except (ValueError, cv2.error):
        capture.release()
        raise

    mm_per_pixel = args.ruler_mm / pixel_span
    stem = args.video.with_suffix("")
    height, width = frame.shape[:2]
    preview_path = Path(f"{stem}_tracked.mp4")
    writer = cv2.VideoWriter(str(preview_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             min(fps, 30), (width, height))
    if not writer.isOpened():
        capture.release()
        writer.release()
        raise ValueError("Could not create the tracked MP4.")
    rows = []
    tracks = {name: [] for name in COLORS}
    try:
        while ok:
            number = len(rows)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            if args.tread_pair:
                points = {"chassis": None, **tread_pair(hsv, args.tread_pair)}
            else:
                points = {name: marker(hsv, COLORS[name]) for name in COLORS}
            if args.pink_strip:
                points["chassis"] = marker_in_strip(hsv, COLORS["chassis"], args.pink_strip)
            for name, point in points.items():
                tracks[name].append(point[1] * mm_per_pixel if point is not None else None)
            upper = points.get("upper")
            lower = points.get("lower")
            separation = math.dist(upper, lower) * mm_per_pixel if upper and lower else None
            rows.append((tracks["chassis"][-1], separation))
            for name, point in points.items():
                if point is not None:
                    center = tuple(round(value) for value in point)
                    cv2.circle(frame, center, 8, (255, 255, 255), 2)
                    cv2.putText(frame, name, (center[0] + 10, center[1]),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            label = f"Frame {number} | {number / fps:.3f} s"
            cv2.putText(frame, label, (12, 32), cv2.FONT_HERSHEY_SIMPLEX,
                        0.85, (0, 0, 0), 5)
            cv2.putText(frame, label, (12, 32), cv2.FONT_HERSHEY_SIMPLEX,
                        0.85, (255, 255, 255), 2)
            writer.write(frame)
            ok, frame = capture.read()
    finally:
        writer.release()
        capture.release()

    contact = args.contact_frame
    y_reference = None
    separation_reference = None
    if contact is not None:
        if not 3 <= contact < len(rows):
            raise ValueError("Contact frame must have at least three preceding frames and be inside the clip.")
        previous = rows[contact - 3:contact]
        if all(y is not None for y, _ in previous):
            y_reference = previous[-1][0]
        if all(gap is not None for _, gap in previous):
            separation_reference = median(gap for _, gap in previous)

    displacements = {}
    for name, trace in tracks.items():
        reference = trace[contact] if contact is not None else None
        displacements[name] = [
            y - reference if y is not None and reference is not None else None for y in trace
        ]

    if args.height_frames and not all(0 <= index < len(rows) for index in args.height_frames):
        raise ValueError("Height comparison frames must both be inside the clip.")
    if report_requested:
        rest, first = args.height_frames
        report_requested = contact <= first < rest
        if (args.plot or args.second_rebound_frame is not None) and not report_requested:
            raise ValueError("For rebound analysis, frame order must be contact, first rebound, then rest.")
        if args.second_rebound_frame is not None and not first < args.second_rebound_frame < rest:
            raise ValueError("The second rebound frame must be between the first rebound and rest.")
    height_reference = args.height_frames[0] if args.height_frames else None
    reference_positions = {
        name: trace[height_reference] if height_reference is not None else None
        for name, trace in tracks.items()
    }
    heights = {
        name: [reference_positions[name] - y if y is not None and reference_positions[name] is not None else None
               for y in trace]
        for name, trace in tracks.items()
    }

    csv_path = Path(f"{stem}_motion.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        csv_writer = csv.writer(output)
        csv_writer.writerow(["frame", "time_s", "time_from_contact_s", "chassis_y_mm_image",
                             "chassis_down_from_precontact_mm", "marker_gap_mm", "local_compression_mm",
                             "pink_down_from_contact_mm", "blue_down_from_contact_mm",
                             "green_down_from_contact_mm", "pink_up_from_reference_mm",
                             "blue_up_from_reference_mm", "green_up_from_reference_mm",
                             "height_reference_frame"])
        for number, (y, gap) in enumerate(rows):
            csv_writer.writerow([
                number, number / fps, (number - contact) / fps if contact is not None else None,
                y, y - y_reference if y is not None and y_reference is not None else None,
                gap, separation_reference - gap if gap is not None and separation_reference is not None and not args.solid else None,
                *(displacements[name][number] for name in tracks),
                *(trace[number] for trace in heights.values()),
                height_reference,
            ])
    print(f"{fps:g} frames/s used for timing. Preview playback is capped at 30 FPS.")
    print(f"Saved {csv_path} and {preview_path}")
    if args.height_frames:
        reference, raised = args.height_frames
        height_between_frames(tracks, reference, raised, args.agreement_mm, bool(args.tread_pair))
    summary = None
    if report_requested:
        first, second, settled = rebound_report(args, stem, heights, fps, plotter)
        blue, green = heights["upper"], heights["lower"]

        def checked_peak(frame):
            if frame is None or any(value is None or value <= 0 for value in (blue[frame], green[frame])):
                return None
            return blue[frame] if abs(blue[frame] - green[frame]) <= args.agreement_mm else None

        first_height, second_height = checked_peak(first), checked_peak(second)
        summary = {
            "first_rebound_mm": first_height,
            "second_rebound_mm": second_height,
            "settling_s": (settled - contact) / fps if settled is not None else None,
            "rebound_reduction_pct": (100 * (1 - second_height / first_height)
                                      if first_height is not None and second_height is not None else None),
        }
    if contact is None:
        if args.height_frames:
            return
        print("Read the first-contact frame number from the preview and rerun with --contact-frame.")
        return

    impact_end = contact + round(args.impact_seconds * fps)
    rebound_end = contact + round(args.rebound_seconds * fps)
    if impact_end >= len(rows) or rebound_end >= len(rows):
        print("The clip ends before a requested window closes. Affected metrics are withheld.")
    impact = rows[contact:impact_end + 1]
    if not args.solid and impact_end < len(rows) and separation_reference is not None and all(gap is not None for _, gap in impact):
        closure = separation_reference - min(gap for _, gap in impact)
        print(f"Peak local compression: {closure:.2f} mm ({100 * closure / separation_reference:.1f}%)"
              if separation_reference > 0 else "Compression unavailable: zero reference gap.")
    elif not args.solid:
        print("Compression unavailable. Check both pocket markers at and just before impact.")

    displacement_summary(displacements, contact, impact_end, rebound_end, args.agreement_mm)
    return summary


if __name__ == "__main__":
    raise SystemExit(main())
