"""Type aliases shared by the schedulers.

The Jetson runs Python 3.6, which has no ``typing.Protocol``, so ``Platform``
exists only for type checkers. Import it under ``if TYPE_CHECKING:`` and refer
to it as a string annotation (``"Platform"``).
"""

from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable

Clock = Callable[[], float]
Sleep = Callable[[float], None]
Log = Callable[[str], None]
JobsRemain = Callable[[], bool]
Row = Dict[str, Any]

if TYPE_CHECKING:
    from typing_extensions import Protocol

    class Platform(Protocol):
        """What the schedulers need from the hardware (JetsonPlatform, or a test fake)."""

        def read_temp_c(self) -> float: ...

        def read_freq_mhz(self) -> float: ...

        def set_affinity(self, pid: int, cores: Iterable[int]) -> None: ...
