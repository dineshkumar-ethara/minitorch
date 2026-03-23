from __future__ import annotations
from typing import TYPE_CHECKING
import minitorch
from . import operators
from .autodiff import Context
if TYPE_CHECKING:
    from typing import Tuple
    from .scalar import Scalar, ScalarLike

def wrap_tuple(x):
    """Turn a possible value into a tuple"""
    pass

def unwrap_tuple(x):
    """Turn a singleton tuple into a value"""
    pass

class ScalarFunction:
    """
    A wrapper for a mathematical function that processes and produces
    Scalar variables.

    This is a static class and is never instantiated. We use `class`
    here to group together the `forward` and `backward` code.
    """

    @classmethod
    def _backward(cls, ctx: Context, d_out: float) -> Tuple[float, ...]:
        pass

    @classmethod
    def _forward(cls, ctx: Context, *inps: float) -> float:
        pass

    @classmethod
    def apply(cls, *vals: 'ScalarLike') -> Scalar:
        pass

class Add(ScalarFunction):
    """Addition function $f(x, y) = x + y$"""

    @staticmethod
    def forward(ctx: Context, a: float, b: float) -> float:
        pass

    @staticmethod
    def backward(ctx: Context, d_output: float) -> Tuple[float, ...]:
        pass

class Log(ScalarFunction):
    """Log function $f(x) = log(x)$"""

    @staticmethod
    def forward(ctx: Context, a: float) -> float:
        pass

    @staticmethod
    def backward(ctx: Context, d_output: float) -> float:
        pass

class Mul(ScalarFunction):
    """Multiplication function"""

    @staticmethod
    def forward(ctx: Context, a: float, b: float) -> float:
        pass

    @staticmethod
    def backward(ctx: Context, d_output: float) -> Tuple[float, float]:
        pass

class Inv(ScalarFunction):
    """Inverse function"""

    @staticmethod
    def forward(ctx: Context, a: float) -> float:
        pass

    @staticmethod
    def backward(ctx: Context, d_output: float) -> float:
        pass

class Neg(ScalarFunction):
    """Negation function"""

    @staticmethod
    def forward(ctx: Context, a: float) -> float:
        pass

    @staticmethod
    def backward(ctx: Context, d_output: float) -> float:
        pass

class Sigmoid(ScalarFunction):
    """Sigmoid function"""

    @staticmethod
    def forward(ctx: Context, a: float) -> float:
        pass

    @staticmethod
    def backward(ctx: Context, d_output: float) -> float:
        pass

class ReLU(ScalarFunction):
    """ReLU function"""

    @staticmethod
    def forward(ctx: Context, a: float) -> float:
        pass

    @staticmethod
    def backward(ctx: Context, d_output: float) -> float:
        pass

class Exp(ScalarFunction):
    """Exp function"""

    @staticmethod
    def forward(ctx: Context, a: float) -> float:
        pass

    @staticmethod
    def backward(ctx: Context, d_output: float) -> float:
        pass

class LT(ScalarFunction):
    """Less-than function $f(x) =$ 1.0 if x is less than y else 0.0"""

    @staticmethod
    def forward(ctx: Context, a: float, b: float) -> float:
        pass

    @staticmethod
    def backward(ctx: Context, d_output: float) -> Tuple[float, float]:
        pass

class EQ(ScalarFunction):
    """Equal function $f(x) =$ 1.0 if x is equal to y else 0.0"""

    @staticmethod
    def forward(ctx: Context, a: float, b: float) -> float:
        pass

    @staticmethod
    def backward(ctx: Context, d_output: float) -> Tuple[float, float]:
        pass