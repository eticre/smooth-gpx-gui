#!/usr/bin/env python3
"""
Pulizia definitiva GPX via FFT con padding e passaggi ricorsivi.
Esporta il grafico di pendenza ed eventualmente il file GPX pulito.
"""

import os
os.environ['KIVY_GL_BACKEND'] = 'angle_sdl2'

from kivy.config import Config
Config.set('graphics', 'backend', 'angle_sdl2')

import argparse
import copy
import os
import sys
import threading
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import gpxpy
except ImportError:
    print("Manca gpxpy. Installa con: pip install gpxpy", file=sys.stderr)
    sys.exit(1)

def haversine(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))

def load_gpx(path):
    with open(path, "r", encoding="utf-8") as f:
        gpx = gpxpy.parse(f)
    lats, lons, eles = [], [], []
    for track in gpx.tracks:
        for seg in track.segments:
            for pt in seg.points:
                if pt.elevation is not None:
                    lats.append(pt.latitude)
                    lons.append(pt.longitude)
                    eles.append(pt.elevation)
    return np.array(lats), np.array(lons), np.array(eles)

def cumulative_distance_m(lats, lons):
    d = np.zeros(len(lats))
    if len(lats) > 1:
        d[1:] = haversine(lats[:-1], lons[:-1], lats[1:], lons[1:])
    return np.cumsum(d)

def resample_track(lats, lons, eles, dist_orig, step=1.0):
    max_dist = dist_orig[-1]
    dist_uniform = np.arange(0, max_dist, step)
    if dist_uniform[-1] < max_dist:
        dist_uniform = np.append(dist_uniform, max_dist)
        
    lat_u = np.interp(dist_uniform, dist_orig, lats)
    lon_u = np.interp(dist_uniform, dist_orig, lons)
    ele_u = np.interp(dist_uniform, dist_orig, eles)
    return lat_u, lon_u, ele_u, dist_uniform

def fft_lowpass_padded(ele, step_m, cutoff_period_m=250.0, passes=3):
    n = len(ele)
    if n < 2 or cutoff_period_m <= 0 or passes <= 0:
        return ele.copy()

    # Padding Riflesso per evitare artefatti ai bordi
    pad_len = max(10, int(n * 0.2))
    padded_ele = np.pad(ele, pad_len, mode='reflect')
    n_padded = len(padded_ele)

    # Rimozione trend lineare
    t = np.arange(n_padded)
    p = np.polyfit(t, padded_ele, 1)
    trend = np.polyval(p, t)
    detrended = padded_ele - trend

    # FFT e filtro Butterworth
    fft_vals = np.fft.fft(detrended)
    freqs = np.fft.fftfreq(n_padded, d=step_m)

    f_cutoff = 1.0 / cutoff_period_m
    gain = 1.0 / (1.0 + (np.abs(freqs) / f_cutoff)**4)
    gain = gain ** passes

    # Antitrasformata
    fft_filtered = fft_vals * gain
    filtered_detrended = np.real(np.fft.ifft(fft_filtered))
    filtered_padded = filtered_detrended + trend

    # Rimozione del padding
    return filtered_padded[pad_len:-pad_len]

def compute_slope_percent(ele, dist, window_m=50.0, step=1.0):
    half_pts = int((window_m / 2.0) / step)
    if half_pts < 1:
        half_pts = 1
        
    n = len(ele)
    slope = np.full(n, np.nan)
    
    for i in range(n):
        lo = max(0, i - half_pts)
        hi = min(n - 1, i + half_pts)
        d_dist = dist[hi] - dist[lo]
        if d_dist > 0:
            slope[i] = ((ele[hi] - ele[lo]) / d_dist) * 100.0
    return slope

def write_clean_gpx(src_path, dst_path, dist_orig, ele_uniform_cleaned,
                    dist_uniform, save_resample_m):
    """Ricampiona i punti GPX e salva le altitudini pulite."""
    with open(src_path, "r", encoding="utf-8") as f:
        gpx = gpxpy.parse(f)

    point_index = 0
    for track in gpx.tracks:
        for seg in track.segments:
            source_points = [pt for pt in seg.points if pt.elevation is not None]
            if not source_points:
                continue

            start_index = point_index
            point_index += len(source_points)
            segment_lats = np.array([pt.latitude for pt in source_points])
            segment_lons = np.array([pt.longitude for pt in source_points])
            segment_dist = cumulative_distance_m(segment_lats, segment_lons)

            if len(source_points) == 1 or segment_dist[-1] <= 0:
                sample_dist = np.array([0.0])
            else:
                sample_dist = np.arange(0, segment_dist[-1], save_resample_m)
                if sample_dist.size == 0 or sample_dist[-1] < segment_dist[-1]:
                    sample_dist = np.append(sample_dist, segment_dist[-1])

            sampled_points = []
            for distance in sample_dist:
                right_index = min(
                    int(np.searchsorted(segment_dist, distance, side="left")),
                    len(source_points) - 1
                )
                left_index = max(0, right_index - 1)
                span = segment_dist[right_index] - segment_dist[left_index]
                fraction = (
                    (distance - segment_dist[left_index]) / span if span > 0 else 0.0
                )
                source_point = source_points[
                    left_index if fraction < 0.5 else right_index
                ]
                point = copy.deepcopy(source_point)
                point.latitude = float(np.interp(distance, segment_dist, segment_lats))
                point.longitude = float(np.interp(distance, segment_dist, segment_lons))
                global_distance = dist_orig[start_index] + distance
                point.elevation = float(np.interp(
                    global_distance, dist_uniform, ele_uniform_cleaned
                ))
                if source_points[left_index].time and source_points[right_index].time:
                    point.time = source_points[left_index].time + (
                        source_points[right_index].time - source_points[left_index].time
                    ) * fraction
                sampled_points.append(point)

            seg.points = sampled_points

    with open(dst_path, "w", encoding="utf-8") as f:
        f.write(gpx.to_xml())

def process_file(input_path, output_path, step=1.0, cutoff_m=250.0, passes=3,
                 slope_m=50.0, ylim_percentile=98.0, gpx_clean=None,
                 save_resample_m=3.0):
    if (step <= 0 or cutoff_m <= 0 or passes <= 0 or slope_m <= 0
            or save_resample_m <= 0):
        raise ValueError(
            "Resample, cutoff, passaggi, finestra pendenza e resampling di salvataggio "
            "devono essere positivi."
        )

    lats, lons, eles = load_gpx(input_path)
    if len(eles) < 3:
        raise ValueError("Punti insufficienti nel file GPX.")

    dist_orig = cumulative_distance_m(lats, lons)
    if dist_orig[-1] <= 0:
        raise ValueError("La traccia GPX non copre alcuna distanza.")
    _, _, eles_u, dist_u = resample_track(lats, lons, eles, dist_orig, step=step)

    cleaned_u = fft_lowpass_padded(
        eles_u, step_m=step, cutoff_period_m=cutoff_m, passes=passes
    )

    slope_orig_u = compute_slope_percent(eles_u, dist_u, window_m=slope_m, step=step)
    slope_cleaned_u = compute_slope_percent(cleaned_u, dist_u, window_m=slope_m, step=step)
    dist_km = dist_u / 1000.0

    residual = eles_u - cleaned_u
    outliers_u = np.abs(residual) > 5.0

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(dist_km, slope_orig_u, color="#1f77b4", lw=1.0, alpha=0.4, label="Originale")
    ax.plot(dist_km, slope_cleaned_u, color="#d62728", lw=2.0, 
            label=f"Pulita (FFT {passes} passaggi, cutoff {cutoff_m}m)")

    if outliers_u.any():
        ax.scatter(dist_km[outliers_u], np.zeros(np.sum(outliers_u)),
                   color="orange", marker="|", s=100, zorder=5, 
                   label=f"Spike rilevati ({int(outliers_u.sum())})")

    ax.axhline(0, color="black", lw=0.6, alpha=0.5)
    ax.set_xlabel("Distanza (km)")
    ax.set_ylabel(f"Pendenza (%) calcolata su {slope_m}m")
    ax.set_title("Pendenza percentuale: Originale vs Pulita (FFT con Padding)")
    ax.grid(True, alpha=0.3)

    if ylim_percentile and 0 < ylim_percentile < 100:
        finite_vals = slope_cleaned_u[np.isfinite(slope_cleaned_u)]
        if finite_vals.size:
            p_hi = np.percentile(np.abs(finite_vals), ylim_percentile)
            ax.set_ylim(-max(p_hi * 1.2, 10.0), max(p_hi * 1.2, 10.0))

    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    if gpx_clean:
        write_clean_gpx(
            input_path, gpx_clean, dist_orig, cleaned_u, dist_u, save_resample_m
        )


def run_cli():
    ap = argparse.ArgumentParser(description="Pulizia GPX definitiva con FFT")
    ap.add_argument("input", help="File GPX di ingresso")
    ap.add_argument("output", help="File immagine di uscita (PNG)")
    ap.add_argument("--step", type=float, default=1.0, help="Resample per l'elaborazione (m)")
    ap.add_argument(
        "--save-resample-m", type=float, default=3.0,
        help="Distanza di resampling dei punti nel GPX salvato (default 3)"
    )
    ap.add_argument("--cutoff-m", type=float, default=250.0, help="Periodo di taglio FFT in metri (default 250)")
    ap.add_argument("--passes", type=int, default=3, help="Passaggi ricorsivi (default 3)")
    ap.add_argument("--slope-m", type=float, default=50.0, help="Finestra calcolo pendenza (m, default 50)")
    ap.add_argument("--ylim-percentile", type=float, default=98.0, help="Limite asse Y (0 = nessun limite)")
    ap.add_argument("--gpx-clean", metavar="FILE", help="(opzionale) salva il GPX con le altitudini pulite")
    args = ap.parse_args()
    try:
        process_file(
            args.input, args.output, step=args.step, cutoff_m=args.cutoff_m,
            passes=args.passes, slope_m=args.slope_m,
            ylim_percentile=args.ylim_percentile, gpx_clean=args.gpx_clean,
            save_resample_m=args.save_resample_m
        )
    except ValueError as exc:
        ap.error(str(exc))

    print(f"Grafico salvato in: {args.output}")
    if args.gpx_clean:
        print(f"GPX pulito salvato in: {args.gpx_clean}")


def run_gui():
    try:
        from kivy.app import App
        from kivy.clock import Clock
        from kivy.core.window import Window
        from kivy.metrics import dp
        from kivy.uix.boxlayout import BoxLayout
        from kivy.uix.button import Button
        from kivy.uix.checkbox import CheckBox
        from kivy.uix.filechooser import FileChooserListView
        from kivy.uix.gridlayout import GridLayout
        from kivy.uix.image import Image
        from kivy.uix.label import Label
        from kivy.uix.popup import Popup
        from kivy.uix.scrollview import ScrollView
        from kivy.uix.textinput import TextInput
    except ImportError as exc:
        raise SystemExit(
            "Kivy is not installed. Start the GUI with: pip install kivy"
        ) from exc

    class SmoothGpxApp(App):
        title = "Smooth GPX"

        def build(self):
            Window.size = (800, 800)
            root = BoxLayout(orientation="vertical", padding=dp(8), spacing=dp(4))
            root.add_widget(Label(
                text="[b]GPX Track Smoothing[/b]",
                markup=True, font_size="18sp", size_hint_y=None, height=dp(28)
            ))

            scroll = ScrollView(do_scroll_x=False)
            content = GridLayout(cols=2, spacing=dp(4), padding=dp(2),
                                 size_hint_y=None, row_default_height=dp(32),
                                 row_force_default=True)
            content.bind(minimum_height=content.setter("height"))
            self.path_input = self._path_field(
                content, "Input GPX file", self._browse_gpx
            )
            self.path_output = self._text_field(content, "Output plot (PNG)")
            self.step = self._text_field(content, "Processing interval (m)", "1.0")
            self.save_resample = self._text_field(
                content, "Saved GPX spacing (m)", "3.0"
            )
            self.cutoff = self._text_field(content, "FFT cutoff (m)", "250.0")
            self.passes = self._text_field(content, "FFT passes", "3", integer=True)
            self.slope = self._text_field(content, "Slope window (m)", "50.0")
            self.percentile = self._text_field(content, "Y-axis limit (%)", "98.0")

            content.add_widget(Label(text="Also export cleaned GPX", halign="left"))
            export_row = BoxLayout(orientation="horizontal")
            self.export_checkbox = CheckBox(
                active=True, size_hint_x=None, width=dp(44)
            )
            export_row.add_widget(self.export_checkbox)
            self.path_clean = TextInput(
                text="", multiline=False, hint_text="Path to cleaned GPX file"
            )
            export_row.add_widget(self.path_clean)
            content.add_widget(export_row)

            scroll.add_widget(content)
            root.add_widget(scroll)
            root.add_widget(Label(
                text="Plot preview", size_hint_y=None, height=dp(24)
            ))
            self.preview = Image(
                allow_stretch=True, keep_ratio=True,
                size_hint_y=1
            )
            root.add_widget(self.preview)

            self.status = Label(text="Select a GPX file to begin.",
                                size_hint_y=None, height=dp(36), halign="left")
            root.add_widget(self.status)
            self.run_button = Button(text="Smooth GPX", size_hint_y=None, height=dp(48))
            self.run_button.bind(on_release=self._process)
            root.add_widget(self.run_button)
            return root

        def _text_field(self, layout, label, value="", integer=False):
            layout.add_widget(Label(text=label, halign="left"))
            field = TextInput(text=value, multiline=False,
                              input_filter="int" if integer else "float")
            layout.add_widget(field)
            return field

        def _path_field(self, layout, label, browse_callback):
            layout.add_widget(Label(text=label, halign="left"))
            row = BoxLayout(orientation="horizontal", spacing=dp(4))
            field = TextInput(multiline=False, hint_text="Path to file")
            button = Button(text="Browse", size_hint_x=None, width=dp(82))
            button.bind(on_release=browse_callback)
            row.add_widget(field)
            row.add_widget(button)
            layout.add_widget(row)
            return field

        def _browse_gpx(self, _button):
            chooser = FileChooserListView(
                path=os.path.expanduser("~"), filters=["*.gpx"], dirselect=False
            )
            actions = BoxLayout(size_hint_y=None, height=dp(44), spacing=dp(8))
            select_button = Button(text="Select")
            cancel_button = Button(text="Cancel")
            actions.add_widget(select_button)
            actions.add_widget(cancel_button)
            wrapper = BoxLayout(orientation="vertical", spacing=dp(8))
            wrapper.add_widget(chooser)
            wrapper.add_widget(actions)
            popup = Popup(title="Select a GPX file", content=wrapper,
                          size_hint=(0.9, 0.9))

            def select_file(_button):
                if chooser.selection:
                    path = chooser.selection[0]
                    self.path_input.text = path
                    base, _ = os.path.splitext(path)
                    self.path_output.text = base + "_slope.png"
                    self.path_clean.text = base + "_clean.gpx"
                    popup.dismiss()
                    self._process(None)

            select_button.bind(on_release=select_file)
            cancel_button.bind(on_release=popup.dismiss)
            popup.open()

        def _process(self, _button):
            input_path = self.path_input.text.strip()
            output_path = self.path_output.text.strip()
            clean_path = self.path_clean.text.strip() if self.export_checkbox.active else None
            if not input_path or not output_path:
                self.status.text = "Enter the GPX file and output plot paths."
                return
            if clean_path == "":
                self.status.text = (
                    "Enter the cleaned GPX path or disable GPX export."
                )
                return

            try:
                options = {
                    "step": float(self.step.text),
                    "save_resample_m": float(self.save_resample.text),
                    "cutoff_m": float(self.cutoff.text),
                    "passes": int(self.passes.text),
                    "slope_m": float(self.slope.text),
                    "ylim_percentile": float(self.percentile.text),
                    "gpx_clean": clean_path,
                }
            except ValueError:
                self.status.text = "Check the numeric values."
                return

            self.run_button.disabled = True
            self.status.text = "Processing..."
            self.preview.source = ""
            threading.Thread(
                target=self._process_worker,
                args=(input_path, output_path, options),
                daemon=True
            ).start()

        def _process_worker(self, input_path, output_path, options):
            try:
                process_file(input_path, output_path, **options)
            except Exception as exc:
                message = str(exc)
                Clock.schedule_once(lambda _dt: self._finish(message), 0)
                return
            message = f"Done. Plot saved to: {output_path}"
            if options["gpx_clean"]:
                message += f" | Cleaned GPX: {options['gpx_clean']}"
            Clock.schedule_once(
                lambda _dt: self._finish(message, output_path), 0
            )

        def _finish(self, message, preview_path=None):
            self.status.text = message
            if preview_path:
                self.preview.source = preview_path
                self.preview.reload()
            self.run_button.disabled = False

    Window.size = (1100, 900)
    SmoothGpxApp().run()


def main():
    if len(sys.argv) == 1:
        run_gui()
    else:
        run_cli()

if __name__ == "__main__":
    main()