from __future__ import annotations

import functools
import os
import pathlib
import shutil
import sys
import threading
import time
from collections.abc import Callable, Generator
from typing import Any

import numpy as np
import pytest

from .. import SubprocessTao
from ..core import is_in_subprocess
from ..errors import TaoCommandError, filter_tao_messages_context
from ..subproc import SubprocessErrorResult, SupportedKwarg, TaoDisconnectedError, _get_result
from ..tao import Tao
from ..util import normalize_path


def test_context_manager_alive():
    with SubprocessTao(
        init_file="$ACC_ROOT_DIR/regression_tests/pipe_test/csr_beam_tracking/tao.init",
        noplot=True,
    ) as tao:
        assert tao.subprocess_alive
    assert not tao.subprocess_alive


def test_crash_and_recovery() -> None:
    init = "-init $ACC_ROOT_DIR/regression_tests/pipe_test/csr_beam_tracking/tao.init -noplot"
    with SubprocessTao(init=init) as tao:
        # tao.init("-init regression_tests/pipe_test/tao.init_plot_line -external_plotting")
        bunch1 = tao.bunch1(ele_id="end", coordinate="x", which="model", ix_bunch="1")

        assert tao._subproc_pipe_ is not None

        with pytest.raises(TaoDisconnectedError):
            # Close the pipe earlier than expected
            tao._subproc_pipe_.send_receive("quit", "", propagate_exceptions=True)
        time.sleep(0.5)

        print("Re-initializing:")
        tao.init(init)
        retry = tao.bunch1(ele_id="end", coordinate="x", which="model", ix_bunch="1")
        assert np.allclose(bunch1, retry)


def tao_custom_command(tao: Tao, value: Any):
    assert isinstance(tao, Tao)
    if isinstance(value, bool):
        return 23
    if isinstance(value, (int, np.ndarray)):
        return value + 1
    return value


@pytest.fixture(scope="module")
def subproc_tao() -> Generator[SubprocessTao]:
    with SubprocessTao(
        init_file="$ACC_ROOT_DIR/regression_tests/pipe_test/csr_beam_tracking/tao.init",
        noplot=True,
    ) as tao:
        yield tao


@pytest.mark.parametrize(
    ("func", "kwargs", "expected_result"),
    [
        pytest.param(
            tao_custom_command,
            {"value": 3},
            4,
            id="int",
        ),
        pytest.param(
            tao_custom_command,
            {"value": np.zeros(3)},
            np.ones(3),
            id="ndarray",
        ),
        pytest.param(
            tao_custom_command,
            {"value": {"a": np.zeros(3), "b": {"c": np.ones(3)}}},
            {"a": np.zeros(3), "b": {"c": np.ones(3)}},
            id="nested-ndarray",
        ),
        pytest.param(
            tao_custom_command,
            {"value": "value"},
            "value",
            id="str",
        ),
        pytest.param(
            tao_custom_command,
            {"value": True},
            23,
            id="bool",
        ),
        pytest.param(
            tao_custom_command,
            {"value": 1.0},
            1.0,
            id="float",
        ),
        pytest.param(
            tao_custom_command,
            {"value": [1.0, {"a": np.zeros(3)}]},
            [1.0, {"a": np.zeros(3)}],
            id="list",
        ),
        pytest.param(
            tao_custom_command,
            {"value": {1.0, 2.0, 3.0}},
            {1.0, 2.0, 3.0},
            id="set",
        ),
        pytest.param(
            tao_custom_command,
            {"value": (1.0, {"a": np.zeros(3)})},
            (1.0, {"a": np.zeros(3)}),
            id="tuple",
        ),
    ],
)
def test_custom_command(
    subproc_tao: SubprocessTao,
    func: Callable,
    kwargs: dict[str, SupportedKwarg],
    expected_result: Any,
) -> None:
    res = subproc_tao.subprocess_call(func, **kwargs)
    if isinstance(expected_result, np.ndarray):
        assert np.all(res == expected_result)
    elif "array(" in str(expected_result):
        # Lazily check the result's string equality
        assert str(res) == str(expected_result)
    else:
        assert res == expected_result


def failure_func(tao: Tao, **kwargs):
    raise ValueError(f"test got kwargs: {kwargs}")


def test_custom_command_exception(subproc_tao: SubprocessTao) -> None:
    with pytest.raises(TaoCommandError) as ex:
        subproc_tao.subprocess_call(failure_func, a=3)
    assert "ValueError: test got kwargs: {'a': 3}" in str(ex.value)


def tao_custom_command_sleep(tao: Tao, delay: float):
    assert isinstance(tao, Tao)
    print(f"Sleeping for {delay}")
    time.sleep(delay)
    print("Done")
    return delay


def test_custom_command_timeout(subproc_tao: SubprocessTao) -> None:
    with (
        SubprocessTao(
            init_file="$ACC_ROOT_DIR/regression_tests/pipe_test/csr_beam_tracking/tao.init",
            noplot=True,
        ) as tao,
        pytest.raises(TimeoutError),
        tao.timeout(0.1),
    ):
        res = tao.subprocess_call(tao_custom_command_sleep, delay=10.0)
        print("subproc result was", res)


def test_custom_command_timeout_success(subproc_tao: SubprocessTao) -> None:
    with subproc_tao.timeout(10.0):
        res = subproc_tao.subprocess_call(tao_custom_command, value=1)
        assert res == 2


def _tao_cmd_raises(tao: Tao, cmd: str):
    """Run a command with raises=True inside the subprocess."""
    return tao.cmd(cmd, raises=True)


def test_error_filter_context_cmd(subproc_tao: SubprocessTao) -> None:
    bad_cmd = "sho ele 100000"

    with pytest.raises(TaoCommandError):
        subproc_tao.cmd(bad_cmd)

    res = subproc_tao.cmd(bad_cmd, raises=False)
    assert not res
    print(subproc_tao._last_output)
    func_names = [msg.function for msg in subproc_tao.last_messages]

    assert "lat_ele1_locator" in func_names

    with filter_tao_messages_context(functions=func_names):
        result = subproc_tao.cmd(bad_cmd, raises=True)
        assert not result
        # assert not subproc_tao.last_output


def test_error_filter_context_cmd_real(subproc_tao: SubprocessTao) -> None:
    arr = subproc_tao.lat_list("*", "ele.s")
    assert isinstance(arr, np.ndarray)
    assert len(arr) > 0

    with pytest.raises(TaoCommandError):
        subproc_tao.evaluate("1/0", raises=True)

    func_names = [msg.function for msg in subproc_tao.last_messages]

    str_list: list[str] = subproc_tao.lat_list("*", "ele.s", flags="-track_only")
    assert isinstance(str_list, list)

    arr = subproc_tao.lat_list("*", "ele.s")
    assert isinstance(arr, np.ndarray)

    assert len(str_list) == len(arr)

    with filter_tao_messages_context(functions=func_names):
        # no 'with raises' block here, as we're filtering it
        output = subproc_tao.evaluate("1/0", raises=True)
        # output still not really useful, but that's OK I suppose.
        assert isinstance(output, np.ndarray)
        assert output.shape == (0,)
        assert "Divide by zero" in subproc_tao.last_messages[0].message
        assert "Invalid expression" in subproc_tao.last_messages[1].message


def test_is_in_subprocess(monkeypatch: pytest.MonkeyPatch):
    assert not is_in_subprocess()
    monkeypatch.setattr(sys, "argv", ["/path/to/pytao/subproc_main.py", "fifo", "shm"])
    assert is_in_subprocess()


def test_get_result_error_no_propagate():
    value: SubprocessErrorResult = {
        "error": "some error",
        "error_cls": "ValueError",
        "traceback": "traceback here",
        "tao_output": "some output",
    }
    result = _get_result(value, propagate_exceptions=False)
    assert result == "some output"


def test_get_result_error_propagate():
    value: SubprocessErrorResult = {
        "error": "boom",
        "error_cls": "RuntimeError",
        "traceback": "tb",
        "tao_output": "out",
    }
    with pytest.raises(TaoCommandError, match="boom"):
        _get_result(value, propagate_exceptions=True)


def test_subprocess_call_after_close():
    def dummy(tao_obj):
        return 1

    with SubprocessTao(
        init_file="$ACC_ROOT_DIR/regression_tests/pipe_test/csr_beam_tracking/tao.init",
        noplot=True,
    ) as tao:
        tao.close_subprocess()
        with pytest.raises(TaoDisconnectedError):
            tao.subprocess_call(dummy)


@pytest.mark.parametrize("exit_command", ["true", "false"])
def test_subprocess_exits_during_startup(monkeypatch: pytest.MonkeyPatch, exit_command: str):
    # The subprocess dies before connecting, e.g. when a debugger's
    # subprocess hook can't find `pytao.subproc_main`: raise, don't hang.
    executable = shutil.which(exit_command)
    if executable is None:
        pytest.skip(f"{exit_command!r} not available")
    monkeypatch.setattr(sys, "executable", executable)

    errors: list[BaseException] = []

    def start() -> None:
        try:
            SubprocessTao(
                init_file="$ACC_ROOT_DIR/regression_tests/pipe_test/csr_beam_tracking/tao.init",
                noplot=True,
            )
        except BaseException as ex:
            errors.append(ex)

    thread = threading.Thread(target=start, daemon=True)
    thread.start()
    thread.join(timeout=30)
    assert not thread.is_alive(), "SubprocessTao hung waiting for the subprocess"
    assert len(errors) == 1
    assert isinstance(errors[0], TaoDisconnectedError)
    assert "exited during startup" in str(errors[0])


def test_send_receive_custom_not_callable():
    with SubprocessTao(
        init_file="$ACC_ROOT_DIR/regression_tests/pipe_test/csr_beam_tracking/tao.init",
        noplot=True,
    ) as tao:
        pipe = tao._subproc_pipe_
        assert pipe is not None
        with pytest.raises(TypeError, match="not callable"):
            pipe.send_receive_custom("not_callable", [], {})  # type: ignore


def test_send_receive_custom_main_module():
    def local_func(tao):
        return 1

    local_func.__module__ = "__main__"

    with SubprocessTao(
        init_file="$ACC_ROOT_DIR/regression_tests/pipe_test/csr_beam_tracking/tao.init",
        noplot=True,
    ) as tao:
        pipe = tao._subproc_pipe_
        assert pipe is not None
        assert pipe.send_receive_custom(local_func, [], {}) == 1


def _get_cwd(tao: Tao) -> str:
    return os.getcwd()


CSR_BEAM_TRACKING_DIR = "$ACC_ROOT_DIR/regression_tests/pipe_test/csr_beam_tracking"


def test_subprocess_cwd_relative_init_file():
    with SubprocessTao(init_file="tao.init", cwd=CSR_BEAM_TRACKING_DIR, noplot=True) as tao:
        expected = normalize_path(CSR_BEAM_TRACKING_DIR)
        assert tao.subprocess_cwd == expected
        assert pathlib.Path(tao.subprocess_call(_get_cwd)).resolve() == expected.resolve()
        assert len(tao.lat_list("*", "ele.name"))


def test_subprocess_cwd_default(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    with SubprocessTao(
        init_file=f"{CSR_BEAM_TRACKING_DIR}/tao.init",
        noplot=True,
    ) as tao:
        assert pathlib.Path(tao.subprocess_call(_get_cwd)).resolve() == tmp_path.resolve()


def test_sys_path_module_function(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    module_dir = tmp_path / "scripts"
    module_dir.mkdir()
    (module_dir / "pytao_test_helpers.py").write_text(
        "def double(tao, x):\n    return 2 * x\n"
    )
    monkeypatch.syspath_prepend(str(module_dir))
    import pytao_test_helpers  # type: ignore[import-not-found]

    try:
        with SubprocessTao(init_file=f"{CSR_BEAM_TRACKING_DIR}/tao.init", noplot=True) as tao:
            assert tao.subprocess_call(pytao_test_helpers.double, 3) == 6
            if hasattr(os, "fork"):
                assert tao.fork_map(pytao_test_helpers.double, [1, 2]) == [2, 4]
    finally:
        del sys.modules["pytao_test_helpers"]


def _get_value(tao: Tao, item: Any, *, scale: int = 1) -> int:
    return item.value * scale


def test_custom_command_main_module_args(
    subproc_tao: SubprocessTao, main_module_class: type
) -> None:
    item = main_module_class(2)
    assert subproc_tao.subprocess_call(_get_value, item) == 2
    assert subproc_tao.subprocess_call(_get_value, item=item, scale=3) == 6


class _Scaler:
    def __init__(self, scale: int) -> None:
        self.scale = scale

    def apply(self, tao: Tao, value: int) -> int:
        return value * self.scale

    def __call__(self, tao: Tao, value: int) -> int:
        return value * self.scale


def _scale(tao: Tao, value: int, scale: int = 1) -> int:
    return value * scale


@pytest.mark.parametrize(
    "func",
    [
        pytest.param(functools.partial(_scale, scale=2), id="module-function-partial"),
        pytest.param(lambda tao, value: value * 2, id="lambda"),
        pytest.param(_Scaler(2).apply, id="bound-method"),
        pytest.param(_Scaler(2), id="callable-instance"),
    ],
)
def test_custom_command_callable_kinds(subproc_tao: SubprocessTao, func: Callable) -> None:
    assert subproc_tao.subprocess_call(func, 3) == 6


def test_custom_command_returns_main_module_instance(
    subproc_tao: SubprocessTao, main_module_class: type
) -> None:
    result = subproc_tao.subprocess_call(lambda tao, cls: cls(5), main_module_class)
    assert isinstance(result, main_module_class)
    assert result.value == 5


def test_custom_command_unpicklable_result(subproc_tao: SubprocessTao) -> None:
    with pytest.raises(TaoCommandError, match="could not be pickled"):
        subproc_tao.subprocess_call(lambda tao: (i for i in range(3)))
    assert subproc_tao.subprocess_call(tao_custom_command, value=1) == 2
