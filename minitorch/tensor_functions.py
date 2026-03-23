"""
Implementation of the autodifferentiation Functions for Tensor.
"""
from __future__ import annotations
import random
from typing import TYPE_CHECKING
import numpy as np
import minitorch
from . import operators
from .autodiff import Context
from .tensor_ops import SimpleBackend, TensorBackend
if TYPE_CHECKING:
    from typing import Any, List, Tuple
    from .tensor import Tensor
    from .tensor_data import UserIndex, UserShape

def wrap_tuple(x):
    """Turn a possible value into a tuple"""
    pass

class Function:

    @classmethod
    def _backward(cls, ctx: Context, grad_out: Tensor) -> Tuple[Tensor, ...]:
        pass

    @classmethod
    def _forward(cls, ctx: Context, *inps: Tensor) -> Tensor:
        pass

    @classmethod
    def apply(cls, *vals: Tensor) -> Tensor:
        pass

class Neg(Function):

    @staticmethod
    def forward(ctx: Context, t1: Tensor) -> Tensor:
        pass

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tensor:
        pass

class Inv(Function):

    @staticmethod
    def forward(ctx: Context, t1: Tensor) -> Tensor:
        pass

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tensor:
        pass

class Add(Function):

    @staticmethod
    def forward(ctx: Context, t1: Tensor, t2: Tensor) -> Tensor:
        pass

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, Tensor]:
        pass

class Mul(Function):

    @staticmethod
    def forward(ctx: Context, a: Tensor, b: Tensor) -> Tensor:
        pass

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, Tensor]:
        pass

class Sigmoid(Function):

    @staticmethod
    def forward(ctx: Context, t1: Tensor) -> Tensor:
        pass

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tensor:
        pass

class ReLU(Function):

    @staticmethod
    def forward(ctx: Context, t1: Tensor) -> Tensor:
        pass

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tensor:
        pass

class Log(Function):

    @staticmethod
    def forward(ctx: Context, t1: Tensor) -> Tensor:
        pass

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tensor:
        pass

class Exp(Function):

    @staticmethod
    def forward(ctx: Context, t1: Tensor) -> Tensor:
        pass

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tensor:
        pass

class Sum(Function):

    @staticmethod
    def forward(ctx: Context, a: Tensor, dim: Tensor) -> Tensor:
        pass

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, float]:
        pass

class All(Function):

    @staticmethod
    def forward(ctx: Context, a: Tensor, dim: Tensor) -> Tensor:
        pass

class LT(Function):

    @staticmethod
    def forward(ctx: Context, a: Tensor, b: Tensor) -> Tensor:
        pass

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, Tensor]:
        pass

class EQ(Function):

    @staticmethod
    def forward(ctx: Context, a: Tensor, b: Tensor) -> Tensor:
        pass

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, Tensor]:
        pass

class IsClose(Function):

    @staticmethod
    def forward(ctx: Context, a: Tensor, b: Tensor) -> Tensor:
        pass

class Permute(Function):

    @staticmethod
    def forward(ctx: Context, a: Tensor, order: Tensor) -> Tensor:
        pass

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, float]:
        pass

class View(Function):

    @staticmethod
    def forward(ctx: Context, a: Tensor, shape: Tensor) -> Tensor:
        pass

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, float]:
        pass

class Copy(Function):

    @staticmethod
    def forward(ctx: Context, a: Tensor) -> Tensor:
        pass

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tensor:
        pass

class MatMul(Function):

    @staticmethod
    def forward(ctx: Context, t1: Tensor, t2: Tensor) -> Tensor:
        pass

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> Tuple[Tensor, Tensor]:
        pass

def zeros(shape: UserShape, backend: TensorBackend=SimpleBackend) -> Tensor:
    """
    Produce a zero tensor of size `shape`.

    Args:
        shape : shape of tensor
        backend : tensor backend

    Returns:
        new tensor
    """
    pass

def rand(shape: UserShape, backend: TensorBackend=SimpleBackend, requires_grad: bool=False) -> Tensor:
    """
    Produce a random tensor of size `shape`.

    Args:
        shape : shape of tensor
        backend : tensor backend
        requires_grad : turn on autodifferentiation

    Returns:
        :class:`Tensor` : new tensor
    """
    pass

def _tensor(ls: Any, shape: UserShape, backend: TensorBackend=SimpleBackend, requires_grad: bool=False) -> Tensor:
    """
    Produce a tensor with data ls and shape `shape`.

    Args:
        ls: data for tensor
        shape: shape of tensor
        backend: tensor backend
        requires_grad: turn on autodifferentiation

    Returns:
        new tensor
    """
    pass

def tensor(ls: Any, backend: TensorBackend=SimpleBackend, requires_grad: bool=False) -> Tensor:
    """
    Produce a tensor with data and shape from ls

    Args:
        ls: data for tensor
        backend : tensor backend
        requires_grad : turn on autodifferentiation

    Returns:
        :class:`Tensor` : new tensor
    """
    pass

def grad_central_difference(f: Any, *vals: Tensor, arg: int=0, epsilon: float=1e-06, ind: UserIndex) -> float:
    pass

def grad_check(f: Any, *vals: Tensor) -> None:
    pass