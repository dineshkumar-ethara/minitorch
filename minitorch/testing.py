from typing import Callable, Generic, Iterable, Tuple, TypeVar
import minitorch.operators as operators
A = TypeVar('A')

class MathTest(Generic[A]):

    @staticmethod
    def neg(a: A) -> A:
        """Negate the argument"""
        pass

    @staticmethod
    def addConstant(a: A) -> A:
        """Add contant to the argument"""
        pass

    @staticmethod
    def square(a: A) -> A:
        """Manual square"""
        pass

    @staticmethod
    def cube(a: A) -> A:
        """Manual cube"""
        pass

    @staticmethod
    def subConstant(a: A) -> A:
        """Subtract a constant from the argument"""
        pass

    @staticmethod
    def multConstant(a: A) -> A:
        """Multiply a constant to the argument"""
        pass

    @staticmethod
    def div(a: A) -> A:
        """Divide by a constant"""
        pass

    @staticmethod
    def inv(a: A) -> A:
        """Invert after adding"""
        pass

    @staticmethod
    def sig(a: A) -> A:
        """Apply sigmoid"""
        pass

    @staticmethod
    def log(a: A) -> A:
        """Apply log to a large value"""
        pass

    @staticmethod
    def relu(a: A) -> A:
        """Apply relu"""
        pass

    @staticmethod
    def exp(a: A) -> A:
        """Apply exp to a smaller value"""
        pass

    @staticmethod
    def explog(a: A) -> A:
        pass

    @staticmethod
    def add2(a: A, b: A) -> A:
        """Add two arguments"""
        pass

    @staticmethod
    def mul2(a: A, b: A) -> A:
        """Mul two arguments"""
        pass

    @staticmethod
    def div2(a: A, b: A) -> A:
        """Divide two arguments"""
        pass

    @staticmethod
    def gt2(a: A, b: A) -> A:
        pass

    @staticmethod
    def lt2(a: A, b: A) -> A:
        pass

    @staticmethod
    def eq2(a: A, b: A) -> A:
        pass

    @staticmethod
    def sum_red(a: Iterable[A]) -> A:
        pass

    @staticmethod
    def mean_red(a: Iterable[A]) -> A:
        pass

    @staticmethod
    def mean_full_red(a: Iterable[A]) -> A:
        pass

    @staticmethod
    def complex(a: A) -> A:
        pass

    @classmethod
    def _tests(cls) -> Tuple[Tuple[str, Callable[[A], A]], Tuple[str, Callable[[A, A], A]], Tuple[str, Callable[[Iterable[A]], A]]]:
        """
        Returns a list of all the math tests.
        """
        pass

    @classmethod
    def _comp_testing(cls):
        pass

class MathTestVariable(MathTest):

    @staticmethod
    def inv(a):
        pass

    @staticmethod
    def sig(x):
        pass

    @staticmethod
    def log(x):
        pass

    @staticmethod
    def relu(x):
        pass

    @staticmethod
    def exp(a):
        pass

    @staticmethod
    def explog(a):
        pass

    @staticmethod
    def sum_red(a):
        pass

    @staticmethod
    def mean_red(a):
        pass

    @staticmethod
    def mean_full_red(a):
        pass

    @staticmethod
    def eq2(a, b):
        pass

    @staticmethod
    def gt2(a, b):
        pass

    @staticmethod
    def lt2(a, b):
        pass

    @staticmethod
    def complex(a):
        pass