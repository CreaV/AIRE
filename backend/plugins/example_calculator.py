"""Example hot-reloadable Python plugin demonstrating @tool rapid extension."""

from __future__ import annotations

import ast
import math
import operator
from typing import Any

from app.tools.registry import tool

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "abs": abs,
    "round": round,
    "pi": math.pi,
    "e": math.e,
}


_MAX_EXPR_LEN = 256


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_FUNCS and isinstance(_SAFE_FUNCS[node.id], float):
        return _SAFE_FUNCS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("幂指数过大")
        return float(_SAFE_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return float(_SAFE_OPS[type(node.op)](_eval_node(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        fn = _SAFE_FUNCS[node.func.id]
        if callable(fn):
            args = [_eval_node(a) for a in node.args]
            if node.func.id == "round":
                if len(args) == 1:
                    return float(round(args[0]))
                if len(args) == 2:
                    return float(round(args[0], int(args[1])))
                raise ValueError("round() 仅支持 1 或 2 个参数")
            return float(fn(*args))
    raise ValueError("不支持的数学表达式节点")


@tool(
    name="safe_calculator",
    description="安全计算数学公式与数值表达式（支持加减乘除、幂、sqrt/sin/cos/log/pi）。",
    require_confirm=False,
)
def safe_calculator(expression: str) -> dict[str, Any]:
    expr = (expression or "").strip()
    if not expr:
        raise ValueError("表达式不能为空")
    if len(expr) > _MAX_EXPR_LEN:
        raise ValueError(f"表达式过长（最多 {_MAX_EXPR_LEN} 字符）")
    tree = ast.parse(expr, mode="eval")
    val = _eval_node(tree.body)
    return {"expression": expression, "result": round(val, 8)}
