"""multitrackpy-gui [RESULT]: start of the program."""
import argparse
import faulthandler
import logging
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='multitrackpy-gui',
        description="Check a tracking result against the videos. RESULT is "
                    "PREFIX_transformation_tracking_leds_to_camera_system.yml, or any other file of the result.")
    parser.add_argument('result', nargs='?', default=None)
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--benchmark', action='store_true',
                        help="measure how fast RESULT can be played and what takes the time, then quit")
    parser.add_argument('--no-3d', action='store_true', help="without 3d view, and without OpenGL")
    args = parser.parse_args(argv)
    if args.benchmark and args.result is None:
        parser.error("--benchmark needs a RESULT")
    faulthandler.enable()  # a crash in Qt or VTK says where in Python it happened
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format='%(message)s')
    try:
        from PySide6 import QtCore, QtGui, QtWidgets
        import pyqtgraph as pg
    except ImportError as e:
        sys.exit(f"The GUI needs further packages: pip install bbo-multitrackpy[gui]  ({e})")
    from multitrackpy.gui import view3d
    from multitrackpy.gui.mainwindow import MainWindow

    pg.setConfigOptions(antialias=True)
    view3d.switched_off = args.no_3d
    QtGui.QSurfaceFormat.setDefaultFormat(view3d.surface_format())
    # A 3d view keeps its OpenGL context when it is dragged out of the window or back
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_ShareOpenGLContexts)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("multitrackpy")
    window = MainWindow(QtCore.QSettings("bbo-lab", "multitrackpy"))
    window.show()
    if args.result is not None:
        window.open(args.result)
    if args.benchmark:
        from multitrackpy.gui import benchmark
        QtCore.QTimer.singleShot(0, lambda: benchmark.run(window))
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
