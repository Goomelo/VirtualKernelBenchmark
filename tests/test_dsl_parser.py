from vkbench.sim.dsl import ForLoop, Instruction, parse_program


def test_parse_simple_loop():
    program = """
    for i in 0:n:8
    vload vx, x, i, 8
    vstore y, i, vx, 8
    endfor
    """
    nodes = parse_program(program)
    assert len(nodes) == 1
    assert isinstance(nodes[0], ForLoop)
    assert nodes[0].var == "i"
    assert len(nodes[0].body) == 2
    assert isinstance(nodes[0].body[0], Instruction)
    assert nodes[0].body[0].op == "vload"
