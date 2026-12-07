from __future__ import annotations

import argparse
import code
import logging
import os
import sys
from typing import Any

from pydantic import ConfigDict, dataclasses

import pytao

from .core import configure_logging
from .errors import TaoInitializationError
from .startup import TaoArgumentParser, TaoStartup, create_tao_cli_parser

logger = logging.getLogger("pytao")


class VersionAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        from . import SubprocessTao
        from . import __version__ as version

        print(f"PyTao {version}")

        try:
            with SubprocessTao.from_lattice_contents(
                """
                beginning[e_tot] = 10e6
                parameter[geometry] = open
                parameter[particle] = electron

                d: drift, L = 0.5

                lat: line = (d)
                use, lat
                """,
                noplot=True,
            ) as tao:
                tao_version = f"{tao.version()} (from {tao.so_lib_file})"
        except Exception as ex:
            print(f"(Unable to determine Tao version: {ex}")
        else:
            print(f"Tao   {tao_version}")

        sys.exit(0)


@dataclasses.dataclass(config=ConfigDict(extra="forbid", validate_assignment=True))
class PytaoArgs(TaoStartup):
    version: bool = False

    pycommand: str | None = None
    pylog: str | None = os.environ.get("PYTAO_LOG", "WARNING") or None
    pylog_file: str | None = os.environ.get("PYTAO_LOG_FILE") or None
    pylog_mode: str | None = None
    pyplot: str | None = None
    pyprefix: str = "`"
    pyscript: str | None = None

    pytao: bool = False
    pyinteractive: bool = True
    pyquiet: bool = False
    pysubprocess: bool = True

    @classmethod
    def from_cli_args(cls, args: list[str] | None = None, exit_on_error: bool = False):
        parser = create_pytao_argparser()
        parser.exit_on_error = exit_on_error
        return parser.parse_args(args, namespace=cls())


DESCRIPTION = ""


def create_pytao_argparser() -> argparse.ArgumentParser:
    parser = TaoArgumentParser(
        description="PyTao command-line interface",
        epilog=DESCRIPTION,
        prog="pytao",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    create_tao_cli_parser(parser)

    parser.add_argument(
        "-V", "--version", action=VersionAction, nargs=0, help="Show version and exit"
    )

    parser.add_argument(
        "--pyplot",
        choices=["mpl", "bokeh"],
        help="Select plotting backend: Matplotlib (mpl) or bokeh",
    )
    parser.add_argument(
        "--pyscript",
        type=str,
        help="Python script filename to run at startup. May use `tao` object.",
    )
    parser.add_argument(
        "--pycommand",
        type=str,
        help="Python command to run at startup. May use `tao` object.",
    )
    parser.add_argument(
        "--pyno-interactive",
        action="store_false",
        dest="pyinteractive",
        help="After running `pycommand`, do not enter interactive mode.",
    )
    parser.add_argument(
        "--pyquiet",
        action="store_true",
        help="Do not show any PyTao banner or welcome messages.",
    )
    parser.add_argument(
        "--pytao",
        action="store_true",
        help="Go straight to interactive Tao mode first.",
    )
    parser.add_argument(
        "--pylog",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help=(
            "Set logging level. Defaults to the PYTAO_LOG environment "
            "variable, or WARNING if unset."
        ),
    )
    parser.add_argument(
        "--pylog-file",
        type=str,
        help=(
            "Write PyTao logs at DEBUG level to this file, in addition to "
            "console logging at the --pylog level. Defaults to the "
            "PYTAO_LOG_FILE environment variable."
        ),
    )
    parser.add_argument(
        "--pylog-mode",
        choices=("quiet", "matching"),
        help=(
            "Logging mode, either 'quiet' or 'matching'. 'quiet' only surfaces "
            "Tao errors to the Python logging ERROR level, the rest remain at DEBUG. "
            "'matching' faithfully brings all Tao error levels to their matching "
            "Python logging levels. INFO->INFO, WARNING->WARNING, ERROR->ERROR. "
            "This mode may be significantly noisier."
        ),
    )
    parser.add_argument(
        "--pyprefix",
        default="`",
        help=(
            "Default prefix for the input text transformer. Every IPython line "
            "that starts with this character will turn into a `tao.cmd()` line."
        ),
    )
    parser.add_argument(
        "--pyno-subprocess",
        action="store_false",
        dest="pysubprocess",
        help="Do not launch Tao in a subprocess.",
    )
    return parser


def _get_implied_init_args(args: PytaoArgs) -> PytaoArgs:
    if not args.lattice_file and not args.init_file:
        args.init_file = "tao.init"
    if args.pyplot != "tao":
        args.external_plotting = True
        args.noplot = True

    return args


def print_header(ipython: bool, startup_message: str, plot: str | None = "") -> None:
    print("-" * len(startup_message))
    print(startup_message)
    print()

    if ipython:
        print("Type `tao.` and hit tab to see available commands.")
    else:
        print("The `tao` object is available.")
        print("Tab completion not available in basic mode.")
        print("To enable tab completion, install IPython: pip install ipython")

    print("-" * len(startup_message))

    if plot == "mpl":
        print()
        print("* Matplotlib mode configured. Pyplot available as `plt`. *")

    elif plot == "bokeh":
        print()
        print("* Bokeh mode configured. *")
        print()
        print(
            "No interactive window is available with Bokeh. To save plots for viewing with a browser: "
        )
        print("  tao.plot('beta', save='beta.html')`")


def init(argv, ipython: bool, exit_on_error=True):
    args = PytaoArgs.from_cli_args(argv[1:], exit_on_error=exit_on_error)
    args.pyplot = os.environ.get("PYTAO_PLOT", args.pyplot or "tao").lower()
    args.plot = args.pyplot

    args = _get_implied_init_args(args)
    if not args.pyquiet:
        startup_message = f"Initializing Tao object with: {args.tao_init}"
        print_header(ipython=ipython, startup_message=startup_message, plot=args.pyplot)

    configure_logging(
        level=args.pylog,
        filename=args.pylog_file,
        mode=args.pylog_mode,
    )

    try:
        tao = args.run(use_subprocess=args.pysubprocess)
    except TaoInitializationError as ex:
        if "Tao will not be able to initialize with the following settings:" in str(ex):
            create_pytao_argparser().print_help()
            sys.exit(1)
        raise

    user_ns: dict[str, Any] = {"tao": tao, "pytao": pytao}
    if args.pyplot == "mpl":
        import matplotlib.pyplot as plt

        user_ns["plt"] = plt
        plt.ion()

    if not args.quiet and tao.init_output:
        for line in tao.init_output:
            print(line)

    if args.command:
        for line in tao.cmd(args.command, raises=False):
            if args.quiet != "all":
                print(line)

    return args, user_ns


def main_python():
    args, user_ns = init(sys.argv, ipython=False)

    # Handle command or script execution
    if args.pycommand:
        exec(args.pycommand, user_ns)

    if args.pyscript:
        with open(args.pyscript) as f:
            script_content = f.read()
        exec(script_content, user_ns)

    console = code.InteractiveConsole(locals=user_ns)
    console.interact(banner="")


def main_ipython():
    import IPython
    from traitlets.config import Config

    args, user_ns = init(sys.argv, ipython=True)

    ipy_argv = ["--no-banner"]
    if args.pyinteractive:
        ipy_argv.append("-i")
    if args.pycommand:
        ipy_argv.append("-c")
        ipy_argv.append(args.pycommand)
    if args.pyscript:
        ipy_argv.append(args.pyscript)

    if len(ipy_argv) > 1:
        logger.debug("Initializing IPython with: %s", ipy_argv)

    conf = Config()
    conf.InteractiveShellApp.exec_lines = ["tao.register_cell_magic()"]

    if args.pyprefix:
        conf.InteractiveShellApp.exec_lines.append(
            f"tao.register_input_transformer({args.pyprefix!r})"
        )

    if args.pytao:
        conf.InteractiveShellApp.exec_lines.append("tao.shell()")

    return IPython.start_ipython(config=conf, user_ns=user_ns, argv=ipy_argv)


def main():
    try:
        import IPython  # noqa
    except ImportError:
        main_python()
    else:
        main_ipython()
