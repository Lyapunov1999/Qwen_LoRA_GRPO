"""Exact arithmetic supervision for isolated research and diagnostics.

This module transforms supplied training expressions. It does not belong in
the model's evaluation or submission-time answer path.
"""

from dataclasses import dataclass
from fractions import Fraction
import re


SUPERVISIONS = ("final", "steps", "simplify", "natural", "decompose", "mixed")
_TOKEN = re.compile(r"\s*([0-9]+|[()+*/-])")
_PRECEDENCE = {"+": 1, "-": 1, "*": 2, "/": 2}
_SYMBOLS = str.maketrans({"×": "*", "÷": "/", "−": "-"})


class TraceError(ValueError):
    """The expression, its label, or a derived trace failed validation."""


def _operand(value: Fraction) -> str:
    return str(value) if value.denominator == 1 else f"({value})"


@dataclass(frozen=True)
class AtomicCalculation:
    operator: str
    left: Fraction
    right: Fraction
    result: Fraction

    @property
    def expression(self) -> str:
        return f"{_operand(self.left)} {self.operator} {_operand(self.right)}"

    @property
    def equation(self) -> str:
        return f"{self.expression} = {self.result}"


@dataclass(frozen=True)
class ArithmeticTrace:
    expression: str
    result: Fraction
    steps: tuple[AtomicCalculation, ...]
    states: tuple[str, ...]
    operand_values: tuple[int, ...]
    parenthesis_depth: int


@dataclass(frozen=True)
class _Binary:
    operator: str
    left: "_Expression"
    right: "_Expression"


_Expression = Fraction | _Binary


class _Parser:
    def __init__(self, source: str):
        expression = source.strip().translate(_SYMBOLS)
        if not expression:
            raise TraceError("Expression is empty")
        if len(expression) > 512:
            raise TraceError("Expression exceeds 512 characters")
        tokens = []
        end = 0
        while end < len(expression):
            match = _TOKEN.match(expression, end)
            if match is None:
                raise TraceError(f"Unsupported token at character {end + 1}")
            tokens.append(match[1])
            end = match.end()
        self.tokens = tokens
        self.position = 0
        self.operand_values: list[int] = []
        self.parenthesis_depth = 0

    def peek(self) -> str:
        return self.tokens[self.position] if self.position < len(self.tokens) else ""

    def take(self) -> str:
        token = self.peek()
        if not token:
            raise TraceError("Unexpected end of expression")
        self.position += 1
        return token

    def parse(self) -> _Expression:
        expression = self.expression(minimum=1, depth=0)
        if self.peek():
            raise TraceError(f"Unexpected token: {self.peek()!r}")
        return expression

    def atom(self, depth: int) -> _Expression:
        token = self.take()
        sign = 1
        if token in {"+", "-"}:
            sign = -1 if token == "-" else 1
            token = self.take()
        if token == "(":
            if depth >= 32:
                raise TraceError("Parenthesis nesting exceeds 32")
            self.parenthesis_depth = max(self.parenthesis_depth, depth + 1)
            expression = self.expression(minimum=1, depth=depth + 1)
            if self.take() != ")":
                raise TraceError("Expected a closing parenthesis")
            return _Binary("-", Fraction(0), expression) if sign < 0 else expression
        if not token.isascii() or not token.isdecimal():
            raise TraceError(f"Expected an optionally signed integer, got {token!r}")
        value = sign * int(token)
        self.operand_values.append(value)
        return Fraction(value)

    def expression(self, minimum: int, depth: int) -> _Expression:
        left = self.atom(depth)
        while _PRECEDENCE.get(self.peek(), 0) >= minimum:
            operator = self.take()
            right = self.expression(_PRECEDENCE[operator] + 1, depth)
            left = _Binary(operator, left, right)
        return left


def _operation(operator: str, left: Fraction, right: Fraction) -> Fraction:
    if operator == "+":
        return left + right
    if operator == "-":
        return left - right
    if operator == "*":
        return left * right
    if right == 0:
        raise TraceError("Division by zero")
    return left / right


def _evaluate(tree: _Expression) -> Fraction:
    if isinstance(tree, Fraction):
        return tree
    return _operation(tree.operator, _evaluate(tree.left), _evaluate(tree.right))


def _format_state(tree: _Expression, minimum: int = 0) -> str:
    if isinstance(tree, Fraction):
        return _operand(tree) if minimum else str(tree)
    precedence = _PRECEDENCE[tree.operator]
    left = _format_state(tree.left, precedence)
    right = _format_state(tree.right, precedence + 1)
    expression = f"{left} {tree.operator} {right}"
    return f"({expression})" if precedence < minimum else expression


def _reduce(tree: _Binary) -> tuple[_Expression, AtomicCalculation]:
    """Reduce exactly one unresolved operation, in AST evaluation order."""
    if isinstance(tree.left, _Binary):
        reduced, step = _reduce(tree.left)
        return _Binary(tree.operator, reduced, tree.right), step
    if isinstance(tree.right, _Binary):
        reduced, step = _reduce(tree.right)
        return _Binary(tree.operator, tree.left, reduced), step
    result = _operation(tree.operator, tree.left, tree.right)
    return result, AtomicCalculation(tree.operator, tree.left, tree.right, result)


def build_trace(expression: str, answer: int | None = None) -> ArithmeticTrace:
    """Parse bounded integer expressions, verify each state, and check the label."""
    parser = _Parser(expression)
    tree = parser.parse()
    result = _evaluate(tree)
    if answer is not None and result != answer:
        raise TraceError(f"Exact result {result} does not match supplied label {answer}")

    steps = []
    states = [_format_state(tree)]
    while isinstance(tree, _Binary):
        tree, step = _reduce(tree)
        steps.append(step)
        states.append(_format_state(tree))
    for state in states:
        if _evaluate(_Parser(state).parse()) != result:
            raise TraceError(f"Reduction changed the expression value at {state!r}")
    return ArithmeticTrace(
        expression, result, tuple(steps), tuple(states), tuple(parser.operand_values), parser.parenthesis_depth
    )


def _decomposed_lines(step: AtomicCalculation) -> tuple[str, ...]:
    """Use decimal place-value products and running sums for integer multiplication."""
    if step.operator != "*" or step.left.denominator != 1 or step.right.denominator != 1:
        return (step.equation,)
    left, right = int(step.left), int(step.right)
    factor, other = (left, right) if abs(left) >= abs(right) else (right, left)
    digits = str(abs(factor))
    parts = [
        int(digit) * 10 ** (len(digits) - index - 1) * (-1 if factor < 0 else 1)
        for index, digit in enumerate(digits)
        if digit != "0"
    ]
    if len(parts) < 2:
        return (step.equation,)
    products = [part * other for part in parts]
    lines = [f"{part} * {other} = {product}" for part, product in zip(parts, products, strict=True)]
    accumulator = products[0]
    for product in products[1:]:
        updated = accumulator + product
        lines.append(f"{accumulator} + {product} = {updated}")
        accumulator = updated
    if sum(parts) != factor or accumulator != step.result:
        raise TraceError(f"Place-value expansion does not preserve {step.equation}")
    return tuple(lines)


def reasoning_lines(
    trace: ArithmeticTrace, supervision: str, difficulty: str | None = None
) -> tuple[str, ...]:
    """Return the canonical reasoning prefix, without the terminal answer line."""
    if supervision == "mixed":
        choices = {"easy": "final", "medium": "steps", "hard": "decompose"}
        if difficulty not in choices:
            raise TraceError("Mixed supervision requires easy, medium, or hard difficulty")
        supervision = choices[difficulty]
    if supervision == "final":
        return ()
    if supervision == "simplify":
        if not trace.steps:
            return ()
        initial, *reduced = trace.states
        return (initial, *(f"= {state}" for state in reduced))
    if supervision == "steps":
        return tuple(step.equation for step in trace.steps)
    if supervision == "natural":
        operators = {"+": "add", "-": "subtract", "*": "multiply", "/": "divide"}
        return tuple(
            f"{'First' if index == 0 else 'Then'}, {operators[step.operator]}: {step.equation}."
            for index, step in enumerate(trace.steps)
        )
    if supervision == "decompose":
        return tuple(line for step in trace.steps for line in _decomposed_lines(step))
    raise TraceError(f"Unknown supervision mode: {supervision!r}")


def render_completion(trace: ArithmeticTrace, supervision: str, difficulty: str | None = None) -> str:
    """Render verified supervision with the unchanged integer FINAL format."""
    if trace.result.denominator != 1:
        raise TraceError(f"Competition answers must be integers, got {trace.result}")
    lines = reasoning_lines(trace, supervision, difficulty)
    if supervision == "decompose" or (supervision == "mixed" and difficulty == "hard"):
        for line in lines:
            expression, result = line.split(" = ")
            if _evaluate(_Parser(expression).parse()) != _evaluate(_Parser(result).parse()):
                raise TraceError(f"Invalid equation in place-value expansion: {line!r}")
    return "\n".join((*lines, f"FINAL: {trace.result}"))


def research_prompt_template(supervision: str, template: str | None = None) -> str:
    """Use the same prompt across all non-final structured supervision variants."""
    from data import DEFAULT_PROMPT_TEMPLATE, validate_prompt_template

    if supervision not in SUPERVISIONS:
        raise TraceError(f"Unknown supervision mode: {supervision!r}")
    template = DEFAULT_PROMPT_TEMPLATE if template is None else template
    validate_prompt_template(template)
    if supervision == "final":
        return template
    return f"{template}\nShow useful calculation steps before the final line when needed."


def derived_subproblems(trace: ArithmeticTrace) -> tuple[tuple[str, int], ...]:
    """Return proper, integer atomic subproblems, deduplicated per source expression."""
    if len(trace.steps) < 2:
        return ()
    return tuple(dict.fromkeys(
        (step.expression, int(step.result))
        for step in trace.steps
        if all(value.denominator == 1 for value in (step.left, step.right, step.result))
    ))
