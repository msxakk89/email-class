"""Tiny, safe arithmetic expressions for combining group scores.

Allowed: numbers, names (group or earlier score names), + - * /, unary minus,
parentheses and the functions max(), min() and mean(). Nothing else is evaluated.
Example: ``priority = "support * max(customer, urgent)"``.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping

_FUNCTIONS = {
    "max": max,
    "min": min,
    "mean": lambda *values: sum(values) / len(values),
}
_BINARY = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b if b else 0.0,
}


class FormulaError(ValueError):
    pass


class Formula:
    def __init__(self, expression: str, allowed: set[str]) -> None:
        self.expression = expression
        try:
            self._tree = ast.parse(expression, mode="eval").body
        except SyntaxError as error:
            raise FormulaError(f"invalid score formula {expression!r}: {error.msg}") from error
        self.names = self._check(self._tree, allowed)

    def _check(self, node: ast.AST, allowed: set[str]) -> set[str]:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return set()
        if isinstance(node, ast.Name):
            if node.id not in allowed:
                raise FormulaError(
                    f"unknown name {node.id!r} in {self.expression!r}; "
                    f"use a hypothesis group or an earlier score: {sorted(allowed)}"
                )
            return {node.id}
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return self._check(node.left, allowed) | self._check(node.right, allowed)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return self._check(node.operand, allowed)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCTIONS
            and node.args
            and not node.keywords
        ):
            names: set[str] = set()
            for arg in node.args:
                names |= self._check(arg, allowed)
            return names
        raise FormulaError(f"unsupported expression in {self.expression!r}: {ast.dump(node)[:60]}")

    def evaluate(self, values: Mapping[str, float]) -> float:
        return float(self._eval(self._tree, values))

    def _eval(self, node: ast.AST, values: Mapping[str, float]) -> float:
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            return float(values.get(node.id, 0.0))
        if isinstance(node, ast.BinOp):
            return _BINARY[type(node.op)](self._eval(node.left, values), self._eval(node.right, values))
        if isinstance(node, ast.UnaryOp):
            return -self._eval(node.operand, values)
        assert isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        return _FUNCTIONS[node.func.id](*(self._eval(arg, values) for arg in node.args))
