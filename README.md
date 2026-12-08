# Smooth GPX GUI

[![Build Windows EXE](https://github.com)](https://github.com)
[![License: MIT](https://shields.io)](LICENSE)

A graphical user interface built with Python and Kivy to view, analyze, and smooth GPS tracks in `.gpx` format.

![Smooth GPX GUI Screenshot](screenshot.png)

## Key Features
* Open and visualize `.gpx` files.
* Apply smoothing filters to reduce GPS noise and clean up tracks and elevation profiles.
* Preview the smoothed results visually before saving.

---

## Download and Run on Windows (`.exe`)

The Windows executable is automatically built via GitHub Actions.

1. Go to the **[Releases](https://github.com)** page (or open the **[Actions](https://github.com)** tab -> latest completed workflow -> **Artifacts**).
2. Download `smooth-gpx-kivy.exe` (or extract it from the downloaded `.zip` archive).
3. Double-click `smooth-gpx-kivy.exe` to launch the application.

### Note on Windows Security Warning (SmartScreen)
Because this is an open-source project without a commercial code-signing certificate, Windows may display a *"Windows protected your PC"* (Microsoft Defender SmartScreen) prompt on first launch:
* Click **More info** and then **Run anyway**.
* On Windows 11, if *Smart App Control* blocks the executable without showing the *Run anyway* button, you can either disable Smart App Control in *Windows Security -> App & browser control* or run the Python script directly from source using the steps below.

---

## Run from Source (Linux / Windows / macOS)

If you already have Python 3.10+ installed on your system:

1. Clone the repository:
   ```bash
   git clone https://github.com
   cd smooth-gpx-gui
   ```

2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the application:
   ```bash
   python smooth-gpx-kivy.py
   ```

## Tech Stack
* **Python 3**
* **Kivy** (Graphical User Interface)
* **gpxpy** (GPX parsing and manipulation)
* **NumPy & Matplotlib** (Numerical processing and plotting)

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
