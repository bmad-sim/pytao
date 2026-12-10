from __future__ import annotations

import contextlib
import io
import logging
import os
import pathlib
import pickle
import queue
import struct
import subprocess
import sys
import tempfile
import threading
import weakref
from collections.abc import Callable, Iterable
from typing import Any, Literal, NotRequired, Union, cast

import cloudpickle
import numpy as np
from typing_extensions import TypedDict, override

from ._shmem_compat import SharedMemory
from .errors import TaoCommandError, TaoForkError, TaoInitializationError
from .fork import R, T, decode_fork_payloads, resolve_max_workers
from .startup import TaoStartup
from .tao import Tao
from .util import normalize_path

logger = logging.getLogger(__name__)

AnyTao = Union[Tao, "SubprocessTao"]

Command = Literal[
    "quit",
    "init",
    "cmd",
    "cmd_real",
    "cmd_integer",
    "function",
    "fork_map",
]
SupportedKwarg = Union[float, int, str, bool, bytes, dict, list, tuple, set, np.ndarray]


class SubprocessRequest(TypedDict):
    command: Command
    arg: str
    kwargs: NotRequired[dict[str, Any]]


class SubprocessErrorResult(TypedDict):
    error: str
    error_cls: str
    traceback: str
    tao_output: str


class SubprocessSuccessResult(TypedDict):
    result: Any
    tao_output: str


SubprocessResult = Union[SubprocessSuccessResult, SubprocessErrorResult]


class TaoDisconnectedError(Exception):
    """The Tao subprocess quit, crashed, or otherwise disconnected."""


def read_pickled_data(pipe):
    """Read pickled data from the pipe."""
    try:
        return pickle.load(pipe)
    except EOFError:
        raise TaoDisconnectedError(
            "Subprocess data transfer reached end of file (EOF)"
        ) from None


def _get_result(
    value: SubprocessResult,
    propagate_exceptions: bool = True,
    initializing: bool = False,
):
    """
    Pick out the result data from the subprocess return value.

    Parameters
    ----------
    value : dict
        The deserialized dictionary result from the subprocess.
    propagate_exceptions : bool, optional
        Re-raise Python exceptions from the subprocess (e.g.,
        TaoInitializationError, uninitialized Tao). This does NOT
        control Tao-level error checking of output lines — that is
        handled separately by ``_check_output_lines`` in the parent.
    initializing : bool, optional
        If True, re-raised exceptions use TaoInitializationError.

    Returns
    -------
    result :
        The deserialized result of the command from the subprocess.
    """
    if not isinstance(value, dict):
        raise ValueError(f"Unexpected result type: {type(value)}")

    if "result" in value:
        return value["result"]
    if "error" in value:
        error = value.get("error")
        error_cls = value.get("error_cls")
        tb = value.get("traceback", "")
        tao_output = value.get("tao_output", "")
        if propagate_exceptions:
            err_cls = TaoInitializationError if initializing else TaoCommandError
            ex = err_cls(
                f"Tao in subprocess raised {error_cls}: {error}",
                tao_output=tao_output,
            )
            if hasattr(ex, "add_note") and callable(ex.add_note):
                ex.add_note(f"Subprocess {tb}")
            raise ex
        logger.error(f"Tao in subprocess raised an error {error_cls}:\n{tb}")
        return tao_output

    raise RuntimeError(f"Unexpected pipe response: {value}")


def _pickle_for_subprocess(obj: Any) -> bytes:
    """
    Pickle `obj` to send to or from the Tao subprocess.

    Falls back to the slower cloudpickle for lambdas, closures, and `__main__`
    objects, which plain pickle references by a name the other process lacks.
    """
    try:
        data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:  # noqa: BLE001
        data = None

    if data is None or b"__main__" in data:
        # Re-pickle so cloudpickle embeds `__main__` definitions.  A false
        # positive on the text "__main__" only costs a re-pickle.
        return cloudpickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    return data


def _pickle_from_subprocess(obj: Any) -> bytes:
    """
    Pickle `obj` to send back from the Tao subprocess or one of its forks.

    Only objects that plain pickle rejects, such as instances of classes the
    caller sent by value, need cloudpickle here, so the payload is not scanned.
    """
    try:
        return pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:  # noqa: BLE001
        return cloudpickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)


_BEAM_TRACK_SHM_FMT = "i"
_BEAM_TRACK_SHM_SIZE = struct.calcsize(_BEAM_TRACK_SHM_FMT)


def _cleanup_shm(shm: SharedMemory) -> None:
    """weakref finalize callback to clean up shared memory."""
    try:
        shm.close()
    except Exception:
        pass
    try:
        shm.unlink()
    except Exception:
        pass


def _forward_sys_path(env: dict[str, str]) -> None:
    """Give the subprocess this process's `sys.path`."""
    paths = [os.path.abspath(path) for path in sys.path]
    pythonpath = env.get("PYTHONPATH")
    if pythonpath:
        paths.extend(pythonpath.split(os.pathsep))
    env["PYTHONPATH"] = os.pathsep.join(
        dict.fromkeys(paths)  # dedupe
    )


def _unblock_fifo_open_on_exit(
    subproc: subprocess.Popen,
    fifo_path: str,
    opened: threading.Event,
) -> None:
    """
    Unblock the parent's FIFO open if the subprocess exits before opening it.

    Opening a FIFO for reading blocks until a writer opens it. If the
    subprocess dies first (e.g., it fails to import `pytao.subproc_main`),
    nothing ever would: open the write end here so the reader sees EOF.
    """
    subproc.wait()
    while not opened.is_set():
        try:
            fd = os.open(fifo_path, os.O_WRONLY | os.O_NONBLOCK)
        except OSError:
            # ENXIO: the reader has not reached its open() yet.
            opened.wait(0.01)
            continue
        os.close(fd)
        return


class _TaoPipe:
    """
    Tao subprocess Pipe helper.

    This corresponds to a single Tao subprocess.  For a new subprocess,
    instantiate another `_TaoPipe` instance.
    """

    _init_queue: queue.Queue
    _subproc: subprocess.Popen
    _fifo: io.BufferedReader | None
    _subprocess_monitor_thread: threading.Thread | None
    _subprocess_env: dict[str, str]
    _subprocess_cwd: pathlib.Path
    _beam_track_shm: SharedMemory

    def __init__(self, env: dict[str, str], cwd: pathlib.Path):
        self._init_queue = queue.Queue(maxsize=1)
        self._subprocess_env = env.copy()
        _forward_sys_path(self._subprocess_env)
        self._subprocess_cwd = cwd
        shm = SharedMemory(create=True, size=_BEAM_TRACK_SHM_SIZE, track=False)
        if shm.buf is not None:
            struct.pack_into(_BEAM_TRACK_SHM_FMT, shm.buf, 0, -1)
        self._beam_track_shm = shm
        weakref.finalize(self, _cleanup_shm, shm)
        self._subproc = self._init_subprocess()

    @property
    def alive(self) -> bool:
        """Subprocess is still running."""
        # No exit code -> is still running
        return self._subproc.poll() is None

    def close(self) -> None:
        """Close the pipe."""
        try:
            self.send_receive("quit", "", propagate_exceptions=False)
        except TaoDisconnectedError:
            pass
        finally:
            _cleanup_shm(self._beam_track_shm)

    def close_forcefully(self) -> None:
        """Close the pipe."""
        try:
            self._subproc.terminate()
        finally:
            _cleanup_shm(self._beam_track_shm)

    def read_beam_track_element(self) -> int:
        """Read the active beam track element index from shared memory."""
        if self._beam_track_shm.buf is None:
            return -1

        return struct.unpack_from(_BEAM_TRACK_SHM_FMT, self._beam_track_shm.buf, 0)[0]

    def _tao_subprocess(self):
        """Subprocess monitor thread.  Cleans up after the subprocess ends."""

        with tempfile.TemporaryDirectory(suffix="_pytao_subproc") as tempdir:
            fifo_path = os.path.join(tempdir, "fifo")
            os.mkfifo(fifo_path, mode=0o600)
            try:
                subproc = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "pytao.subproc_main",
                        fifo_path,
                        self._beam_track_shm.name,
                    ],
                    stdin=subprocess.PIPE,
                    env=self._subprocess_env,
                    cwd=self._subprocess_cwd,
                )
            except Exception as ex:
                # Report the exception back to the main thread so it can be
                # re-raised appropriately.
                self._init_queue.put(ex)
                raise

            opened = threading.Event()
            threading.Thread(
                target=_unblock_fifo_open_on_exit,
                args=(subproc, fifo_path, opened),
                daemon=True,
            ).start()
            try:
                fifo = open(fifo_path, "rb")
            except Exception as ex:
                subproc.kill()
                self._init_queue.put(ex)
                raise
            finally:
                opened.set()

            code = subproc.poll()
            if code is not None:
                fifo.close()
                if subproc.stdin is not None:
                    subproc.stdin.close()
                self._init_queue.put(
                    TaoDisconnectedError(
                        f"The Tao subprocess exited during startup (exit code {code}). "
                        f"Check its output above. Command: {subproc.args}"
                    )
                )
                return

            with fifo as self._fifo:
                self._subproc = subproc
                self._init_queue.put(subproc)

                assert subproc.stdin is not None
                try:
                    code = subproc.wait()
                    if code != 0:
                        logger.warning(f"Subprocess exited with error code {code}")
                    else:
                        logger.debug("Subprocess exited without error")
                finally:
                    self._subprocess_monitor_thread = None
                    self._fifo = None

    def _send(self, cmd: Command, argument: str, **kwargs: SupportedKwarg):
        """Send `cmd` with `argument` over the pipe."""
        assert self._subproc.stdin is not None
        req: SubprocessRequest = {"command": cmd, "arg": argument}
        if kwargs:
            req["kwargs"] = kwargs
        pickle.dump(req, self._subproc.stdin, protocol=pickle.HIGHEST_PROTOCOL)
        self._subproc.stdin.flush()

    def _receive(self) -> SubprocessResult:
        """Read back the command result from the subprocess."""
        if self._fifo is None:
            raise TaoDisconnectedError("The SubprocessTao pipe is closed")
        return read_pickled_data(self._fifo)

    def _init_subprocess(self) -> subprocess.Popen:
        """Initialize the Tao subprocess, the pipe, and monitor thread."""
        logger.debug("Initializing Tao subprocess")
        self._subprocess_monitor_thread = threading.Thread(
            target=self._tao_subprocess,
            daemon=True,
        )
        self._subprocess_monitor_thread.start()
        start = self._init_queue.get()
        if not isinstance(start, subprocess.Popen):
            if isinstance(start, Exception):
                raise start
            else:
                raise NotImplementedError(
                    f"Failed to start Tao subprocess, unknown error: {type(start).__name__}"
                )
        self._subproc = start

        return self._subproc

    def send_receive(self, cmd: Command, argument: str, propagate_exceptions: bool = True):
        """
        Send a command and receive a result through the pipe.

        Parameters
        ----------
        cmd : one of {"init", "cmd", "cmd_real", "cmd_integer", "quit", "function"}
            The command class to send.
        argument : str
            The argument to send to the command.
        propagate_exceptions : bool
            Re-raise Python exceptions from the subprocess.

        Returns
        -------
        tao_output : str
            Raw Tao output for the command.
        result : Any
            The final deserialized result of the command - which may be an ndarray,
            a list of dictionaries, a list of strings, and so on.
        """
        try:
            self._send(cmd, argument)
            received = self._receive()
            result = _get_result(
                received,
                propagate_exceptions=propagate_exceptions,
                initializing=cmd == "init",
            )
            return received["tao_output"], result
        except BrokenPipeError:
            if cmd == "quit":
                return "", None
            raise TaoCommandError(
                f"Tao command {cmd}({argument!r}) was unable to complete as the subprocess "
                f"has already exited."
            )

    def send_receive_custom(
        self,
        func: Callable,
        args: list[SupportedKwarg],
        kwargs: dict[str, SupportedKwarg],
    ):
        """
        Run a custom function in the subprocess and retrieve its result.

        Parameters
        ----------
        func: callable
            The function to call.
        args : list of SupportedKwarg
            Positional arguments for the function.
        kwargs : dict of str to SupportedKwarg
            Keyword arguments for the function.

        Returns
        -------
        tao_output : str
            Raw Tao output for the command.
        result : Any
            The final deserialized result of the command - which may be an ndarray,
            a list of dictionaries, a list of strings, and so on.
        """

        if not callable(func):
            raise TypeError(f"Object of type {type(func).__name__} is not callable")

        try:
            self._send(
                "function",
                "",
                # Separate from `func`: a `__main__` function takes the
                # cloudpickle path, which should not re-pickle large arguments.
                func=_pickle_for_subprocess(func),
                call_args=_pickle_for_subprocess((args, kwargs)),
            )
            received = self._receive()
            return _get_result(received, propagate_exceptions=True)
        except BrokenPipeError:
            raise TaoCommandError(
                f"Function {getattr(func, '__name__', repr(func))}() was unable to complete "
                f"as the subprocess has already exited."
            )

    def send_receive_fork_map(
        self,
        func: Callable,
        items: Iterable,
        *,
        max_workers: int | None,
        timeout: float | None,
        raises: bool,
        omp_num_threads: int | None,
    ) -> list:
        """
        Run `fork_map` in the subprocess and decode its results here.

        `func` and `items` are pre-pickled so the subprocess unpickles them
        inside its error handling.  A `TaoForkError`/`TimeoutError` returned
        as the result is re-raised.
        """
        func_payload = _pickle_for_subprocess(func)
        items_payload = _pickle_for_subprocess(list(items))
        try:
            self._send(
                "fork_map",
                "",
                func=func_payload,
                items=items_payload,
                max_workers=max_workers,
                timeout=timeout,
                raises=raises,
                omp_num_threads=omp_num_threads,
            )
            received = self._receive()
        except BrokenPipeError:
            raise TaoCommandError(
                "fork_map was unable to complete as the subprocess has already exited."
            ) from None

        result = _get_result(received, propagate_exceptions=True)
        if isinstance(result, BaseException):
            raise result
        return decode_fork_payloads(result, raises)


@contextlib.contextmanager
def subprocess_timeout_context(
    taos: list[SubprocessTao],
    timeout: float,
    *,
    timeout_hook: Callable[[], None] | None = None,
):
    """
    Context manager to set a timeout for a block of SubprocessTao calls.

    Note that there is no possibility for a graceful timeout. In the event
    of a timeout, all subprocesses will be terminated.

    Parameters
    ----------
    taos : list of SubprocessTao
    timeout : float
        The timeout duration in seconds.
    timeout_hook : callable, optional
        An alternative hook to call when the timeouts occur.
        This replaces the built-in subprocess-closing hook.

    Yields
    ------
    None
        Yields control back to the calling context.

    Raises
    ------
    TimeoutError
        If the block of code does not execute within `when` seconds.
        The Tao subprocesses are forcefully terminated at this point.
    """
    timed_out = False

    def monitor():
        if evt.wait(timeout):
            return

        nonlocal timed_out
        timed_out = True

        if timeout_hook is not None:
            timeout_hook()
        else:
            for tao in taos:
                try:
                    tao.close_subprocess(force=True)
                except Exception:
                    logger.debug("Subprocess close fail", exc_info=True)

    evt = threading.Event()
    monitor_thread = threading.Thread(daemon=True, target=monitor)
    monitor_thread.start()
    try:
        yield
    except TaoDisconnectedError:
        if not timed_out:
            # Tao disconnected, but not due to our timeout
            raise
        # Otherwise, the reason for disconnection was our timeout closure.

    evt.set()
    monitor_thread.join()
    if timed_out:
        raise TimeoutError(
            f"Operation timed out after {timeout} seconds. Closing Tao subprocesses."
        )


class SubprocessTao(Tao):
    """
    Subprocess helper for Tao.

    This special version of the `Tao` class executes a Python subprocess which
    interacts with Tao through ctypes.

    This can be used exactly as the normal `Tao` object with the primary added
    benefit that Fortran crashes will not affect the main Python process.

    For full parameter information, see the `Tao` class documentation.

    Usage
    -----

    When creating many `SubprocessTao` objects, ensure to close the subprocess
    when done with it.  This can be done manually:

        >>> tao.close_subprocess()

    Or automatically by way of a context manager:

        >>> with SubprocessTao(init_file="$ACC_ROOT_DIR/bmad-doc/tao_examples/cbeta_cell/tao.init", plot=True) as tao:
        ...     tao.plot("floor")

    To add a new environment variable in addition to the parent process
    environment:

        >>> import os
        >>> with SubprocessTao(init_file="...", env={**os.environ, "NEW_VAR": "NEW_VALUE"}) as tao:
        ...     print(tao.version())

    Parameters
    ----------
    env : dict[str, str] or None, optional
        Environment variables to use for the subprocess.  If None, defaults to
        `os.environ`.
    cwd : pathlib.Path or str, optional
        The current working directory to use when spawning the subprocess.
        Any filenames used in initializing Tao will be relative to this.
        Supports environment variables and home directory (`~`) references.
        By default, this is the current working directory of your Python
        process.

    Attributes
    ----------
    subprocess_env : dict[str, str]
        Environment variables to use for the subprocess.  It is recommended to
        use a new `SubprocessTao` instance in order to update these environment
        variables. However, while this dictionary may be updated in place, it
        will only be applied after the next subprocess starts and initializes.
        That is, `tao.close_subprocess()` and `tao.init()`.
    """

    _subproc_pipe_: _TaoPipe | None
    subprocess_env: dict[str, str]
    subprocess_cwd: pathlib.Path

    def __init__(
        self,
        *args,
        env: dict[str, str] | None = None,
        cwd: str | pathlib.Path | None = None,
        **kwargs,
    ):
        self._subproc_pipe_ = None
        self.subprocess_env = dict(env if env is not None else os.environ)
        self.subprocess_cwd = normalize_path(cwd) if cwd is not None else pathlib.Path(".")

        try:
            super().__init__(*args, **kwargs)
        except Exception:
            try:
                self.close_subprocess()
            except Exception as ex:
                logger.debug("Failed to close subprocess: %s", ex)
            raise

    @property
    def subprocess_alive(self) -> bool:
        """Subprocess is still running."""
        if not self._subproc_pipe_:
            return False
        return self._subproc_pipe_.alive

    def _require_pipe(self) -> _TaoPipe:
        """The pipe to the running subprocess, or raise `TaoDisconnectedError`."""
        pipe = self._subproc_pipe_
        if pipe is None or not pipe.alive:
            raise TaoDisconnectedError(
                "Tao subprocess is no longer running. Make a new `SubprocessTao` "
                "object or reinitialize with `.init()`."
            )
        return pipe

    def close_subprocess(self, *, force: bool = False) -> None:
        """Close the Tao subprocess."""
        if self._subproc_pipe_ is not None:
            if force:
                self._subproc_pipe_.close_forcefully()
            else:
                self._subproc_pipe_.close()
        self._subproc_pipe_ = None

    @contextlib.contextmanager
    def timeout(self, when: float):
        """
        Context manager to set a timeout for a block of SubprocessTao calls.

        Note that there is no possibility for a graceful timeout. In the event
        of a timeout, the subprocess will be terminated.

        Parameters
        ----------
        when : float
            The timeout duration in seconds.

        Yields
        ------
        None
            Yields control back to the calling context.

        Raises
        ------
        TimeoutError
            If the block of code does not execute within `when` seconds.
            The Tao subprocess is forcefully terminated at this point.
        """
        with subprocess_timeout_context([self], timeout=when):
            yield

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close_subprocess()

    def __del__(self) -> None:
        try:
            self.close_subprocess()
        except Exception:
            pass

    def _send_command_through_pipe(self, command: Command, tao_cmdline: str, raises: bool):
        """
        Send a command to the subprocess and process the result.

        The subprocess always runs Tao commands with ``raises=False``. All
        Tao-level error checking is done here in the parent process via
        ``_check_output_lines``, which respects the parent's
        ``error_filter_context``.

        Uncaught errors in the subprocess will be propagated regardless of
        ``raises``.
        """
        output, result = self._require_pipe().send_receive(command, tao_cmdline)
        output_lines = output.splitlines()
        self._last_output = output_lines

        if command == "init":
            raw_output, messages = self._check_output_lines(
                tao_cmdline, output_lines, raises=False
            )
            for msg in messages:
                self._log(tao_cmdline, msg)
        else:
            raw_output, messages = self._check_output_lines(
                tao_cmdline, output_lines, raises=raises
            )
            for msg in messages:
                self._log(tao_cmdline, msg)
            if command == "cmd":
                result = raw_output

        return result

    def subprocess_call(self, func: Callable, *args, **kwargs):
        """
        Run a custom function in the subprocess.

        Any picklable callable works, including a `lambda`, a closure, a
        `functools.partial`, or a function defined in a notebook or script.
        The first argument passed will be the `tao` object, and the remainder
        of the arguments are user-specified by either positional or keyword
        argument.  The arguments and the return value must be picklable.
        """
        return self._require_pipe().send_receive_custom(func, args, kwargs)

    def fork_map(
        self,
        func: Callable[[Tao, T], R],
        items: Iterable[T],
        *,
        max_workers: int | None = None,
        timeout: float | None = None,
        raises: bool = True,
        omp_num_threads: int | None = 1,
    ) -> list[R | TaoForkError]:
        """
        Run `func(tao, item)` for each item in a forked copy of the Tao subprocess.

        Each child starts from a copy of the current Tao state, so nothing is
        re-initialized and changes in one child never affect another or this
        object.  Only the subprocess is forked, never the calling process.

        Parameters
        ----------
        func : callable
            Called as `func(tao, item)` in the child; the return value must be
            picklable.
        items : iterable
            Items to process.  Results keep this order.
        max_workers : int, optional
            Concurrent children.  Defaults to the CPU count; negative values
            count back from it (`-1` leaves one CPU free).  Zero is invalid.
        timeout : float, optional
            Overall limit in seconds.  On expiry all children are killed and
            `TimeoutError` is raised.
        raises : bool, default=True
            If True, the first failure raises `TaoForkError` and kills the
            rest.  If False, failures are returned in place as `TaoForkError`.
        omp_num_threads : int or None, default=1
            OpenMP threads each child may use.  `None` leaves the setting the
            child inherited; see Notes before using anything but 1.

        Returns
        -------
        list
            One entry per item, in input order.

        Raises
        ------
        TaoForkError
            A child failed, crashed, or returned an unreadable result.
        TimeoutError
        NotImplementedError
            No `os.fork()` on this platform (Windows).

        Notes
        -----
        Use `noplot=True` or external plotting; Tao plot windows are not
        fork-safe.

        libtao links OpenMP, and a forked child has none of the subprocess's
        OpenMP worker threads.  Children are single-threaded by default, which
        is safe with every OpenMP runtime and avoids oversubscription.  With
        more threads, a libtao built against GNU libgomp can hang in a child
        once the subprocess has run a parallel region; LLVM libomp does not.

        Examples
        --------
        >>> def scan(tao, k1):
        ...     tao.cmd(f"set ele Q1 k1 = {k1}")
        ...     return tao.ele_twiss("Q2")["beta_a"]
        >>> tao.fork_map(scan, np.linspace(0.0, 2.0, 21), max_workers=4)
        """
        if not hasattr(os, "fork"):
            raise NotImplementedError("fork_map requires os.fork(), which is unavailable here")
        return self._require_pipe().send_receive_fork_map(
            func,
            items,
            max_workers=resolve_max_workers(max_workers),
            timeout=timeout,
            raises=raises,
            omp_num_threads=omp_num_threads,
        )

    def _init_backend(self, startup: TaoStartup):
        # Backend initialization: this is the hook for either Tao or SubprocessTao
        # to do its thing.
        self._reset_graph_managers()
        if not self.subprocess_alive:
            logger.debug("Reinitializing Tao subprocess")
            self._subproc_pipe_ = _TaoPipe(env=self.subprocess_env, cwd=self.subprocess_cwd)

        return self._send_command_through_pipe("init", startup.tao_init, raises=True)

    @override
    def cmd(self, cmd: str, raises: bool = True) -> list[str]:
        """Runs a command, and returns the output."""
        logger.debug(f"Tao> {cmd}")
        return self._send_command_through_pipe("cmd", cmd, raises=raises)

    @override
    def cmd_real(self, cmd: str, raises: bool = True) -> np.ndarray | None:
        """Runs a command, and returns a floating point array."""
        return cast(
            np.ndarray | None,
            self._send_command_through_pipe("cmd_real", cmd, raises=raises),
        )

    @override
    def cmd_integer(self, cmd: str, raises: bool = True) -> np.ndarray | None:
        """Runs a command, and returns an integer array."""
        return cast(
            np.ndarray | None,
            self._send_command_through_pipe("cmd_integer", cmd, raises=raises),
        )

    def get_active_beam_track_element(self) -> int:
        """Get the active element index being tracked via shared memory."""
        assert self._subproc_pipe_ is not None
        return self._subproc_pipe_.read_beam_track_element()
