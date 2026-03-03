from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


class DSLParseError(ValueError):
    pass


@dataclass
class Instruction:
    op: str
    args: List[str]
    line: int


@dataclass
class ForLoop:
    var: str
    start: str
    end: str
    step: str
    body: List["Node"] = field(default_factory=list)
    line: int = 0


Node = Instruction | ForLoop


def _parse_for(line: str, line_no: int) -> ForLoop:
    # Syntax: for i in 0:n:8
    parts = line.split()
    if len(parts) != 4 or parts[0] != "for" or parts[2] != "in":
        raise DSLParseError(f"Line {line_no}: invalid for syntax: '{line}'")
    var = parts[1]
    bounds = parts[3].split(":")
    if len(bounds) != 3:
        raise DSLParseError(f"Line {line_no}: for range must be start:end:step")
    start, end, step = bounds
    return ForLoop(var=var, start=start.strip(), end=end.strip(), step=step.strip(), line=line_no)


def _parse_instruction(line: str, line_no: int) -> Instruction:
    op_and_rest = line.split(maxsplit=1)
    op = op_and_rest[0].strip().lower()
    arg_text = op_and_rest[1] if len(op_and_rest) > 1 else ""
    args = [a.strip() for a in arg_text.split(",")] if arg_text else []
    return Instruction(op=op, args=args, line=line_no)


def parse_program(text: str) -> List[Node]:
    root: List[Node] = []
    stack: List[ForLoop] = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("for "):
            loop = _parse_for(line, line_no)
            if stack:
                stack[-1].body.append(loop)
            else:
                root.append(loop)
            stack.append(loop)
            continue
        if line == "endfor":
            if not stack:
                raise DSLParseError(f"Line {line_no}: endfor without matching for")
            stack.pop()
            continue
        instr = _parse_instruction(line, line_no)
        if stack:
            stack[-1].body.append(instr)
        else:
            root.append(instr)
    if stack:
        raise DSLParseError(f"Unclosed loop started at line {stack[-1].line}")
    return root
