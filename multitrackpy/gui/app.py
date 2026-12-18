"""multitrackpy-gui [RESULT]: start of the program."""
import argparse
import faulthandler
import logging
import signal
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='multitrackpy-gui',
        description="Check a tracking result against the videos. RESULT is "
                    "PREFIX_transformation_tracking_leds_to_camera_system.yml, or any other file of the result.")
    parser.add_argument('result', nargs='?', default=None)
    parser.add_argument('entry', nargs='?', default=None, help="with --importer: what else says which result it is")
    parser.add_argument('--importer', default=None, metavar='NAME',
                        help="RESULT is another file that names the result: with '--importer behaviortracking DATASET "
                             "[GROUP/NAME]' a dataset file of the framework behaviortracking and an entry of its results")
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--benchmark', action='store_true',
                        help="measure how fast RESULT can be played and what takes the time, then quit")
    parser.add_argument('--no-3d', action='store_true', help="without 3d view, and without OpenGL")
    args = parser.parse_args(argv)
    if args.benchmark and args.result is None:
        parser.error("--benchmark needs a RESULT")
    if args.importer is not None:
        from multitrackpy import importer
        if args.result is None:
            parser.error("--importer needs a file")
        try:
            args.result = importer.get(args.importer).result_file(args.result, args.entry)
        except ValueError as e:
            parser.error(str(e))
        if not args.result.exists():
            parser.error(f"There is no result yet: {args.result}")
    elif args.entry is not None:
        parser.error(f"unrecognized arguments: {args.entry}")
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

    def begin(tries=100):
        # Only when the window is on the screen: a question that is asked before may stay invisible (Wayland), and
        # the window waits for its answer
        if tries and not window.windowHandle().isExposed():
            QtCore.QTimer.singleShot(20, lambda: begin(tries - 1))
            return
        opened = args.result is not None and window.open(args.result)
        if args.benchmark and not opened:
            app.exit(1)
        elif args.benchmark:
            from multitrackpy.gui import benchmark
            benchmark.run(window)

    QtCore.QTimer.singleShot(0, begin)
    # Ctrl+C ends the program at once. Python's own handler would wait until Qt calls Python the next time
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
