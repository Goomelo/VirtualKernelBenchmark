from vkbench.core.arch import get_arch
from vkbench.core.task import check_correctness, generate_case, load_task, run_reference
from vkbench.sim.interpreter import Interpreter


def test_elementwise_add_baseline_correct():
    task = load_task("elementwise_add")
    inputs, outputs, params = generate_case(task, seed=123)
    expected = run_reference(task, inputs, params)
    result = Interpreter(get_arch("simd8_spad4k")).run(task.baseline_kernel, inputs, outputs, params)
    ok, err = check_correctness(task, result.outputs, expected)
    assert ok, err
    assert result.cycles > 0
