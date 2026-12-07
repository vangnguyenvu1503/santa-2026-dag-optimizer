"""Fast, guaranteed-valid baseline solver using adaptive power-of-two radix tables."""

from __future__ import annotations

from src.solvers.base import BaseSolver, Program
from src.verifier import Puzzle


class BaselineSolver(BaseSolver):
    """Constructs all targets using the shortest of binary or base-2^k Horner schemes.

    For each puzzle, evaluates pure binary double-and-add (`B=2`) and radix-`B`
    Horner evaluation (`B in {4, 8, 16, 32}`) with a shared digit table in registers,
    picking the shortest valid program. Because every partial Horner value is a
    prefix of the target, every intermediate result stays strictly within
    `[1, target] <= [1, value_limit]`.
    """

    name: str = "baseline"

    def __init__(self, candidate_bases: tuple[int, ...] = (2, 4, 8, 16, 32)) -> None:
        self.candidate_bases = candidate_bases

    def solve(self, puzzle: Puzzle) -> Program:
        uncovered = sorted(set(puzzle.targets) - set(puzzle.starting_values))
        if not uncovered:
            return []

        candidates: list[Program] = []
        if 2 in self.candidate_bases:
            candidates.append(self._solve_binary(puzzle, uncovered))

        max_target = uncovered[-1]
        for base in self.candidate_bases:
            if base <= 2:
                continue
            if base & (base - 1) != 0:
                continue
            if base <= max_target and base <= puzzle.value_limit and base + 1 <= puzzle.registers:
                candidates.append(self._solve_radix(puzzle, uncovered, base))

        if not candidates:
            return self._solve_binary(puzzle, uncovered)
        return min(candidates, key=len)

    @staticmethod
    def _solve_binary(puzzle: Puzzle, uncovered: list[int]) -> Program:
        prog: Program = []
        sv = puzzle.starting_values
        num_regs = puzzle.registers

        if 1 in sv:
            one_reg = sv.index(1)
        else:
            one_reg = len(sv) if len(sv) < num_regs else 0
            prog.append(["/", 0, 0, one_reg])

        # Prefer an unused register for the accumulator; fall back to any reg != one_reg.
        acc_reg = next(
            (r for r in range(len(sv), num_regs) if r != one_reg),
            next(r for r in range(num_regs) if r != one_reg),
        )

        for target in uncovered:
            if target == 1:
                continue
            bits = bin(target)[2:]  # Always starts with '1', len >= 2.
            prog.append(["+", one_reg, one_reg, acc_reg])
            if bits[1] == "1":
                prog.append(["+", acc_reg, one_reg, acc_reg])
            for bit in bits[2:]:
                prog.append(["+", acc_reg, acc_reg, acc_reg])
                if bit == "1":
                    prog.append(["+", acc_reg, one_reg, acc_reg])

        return prog

    @staticmethod
    def _to_base_digits(value: int, base: int) -> list[int]:
        digits: list[int] = []
        while value > 0:
            value, rem = divmod(value, base)
            digits.append(rem)
        digits.reverse()
        return digits

    def _solve_radix(self, puzzle: Puzzle, uncovered: list[int], base: int) -> Program:
        prog: Program = []
        sv = puzzle.starting_values
        num_regs = puzzle.registers

        # Reuse any starting values already in 1..base.
        val_to_reg: dict[int, int] = {}
        for idx, val in enumerate(sv):
            if 1 <= val <= base and val not in val_to_reg:
                val_to_reg[val] = idx

        used_regs = set(val_to_reg.values())
        # Prefer registers outside starting_values first, then any unused register.
        free_regs = [r for r in range(len(sv), num_regs) if r not in used_regs] + [
            r for r in range(len(sv)) if r not in used_regs
        ]

        # Step 1: Ensure constant 1 exists (must happen before register 0 could be overwritten).
        if 1 not in val_to_reg:
            one_reg = free_regs.pop(0)
            prog.append(["/", 0, 0, one_reg])
            val_to_reg[1] = one_reg

        # Determine which base-B digits are needed across targets not yet in val_to_reg.
        target_digits: list[tuple[int, list[int]]] = []
        max_digit = 1
        for target in uncovered:
            if target in val_to_reg:
                continue
            digits = self._to_base_digits(target, base)
            target_digits.append((target, digits))
            for d in digits:
                if d > max_digit:
                    max_digit = d

        # Step 2: Populate sequential digit table 2..max_digit (1 op per missing digit).
        for val in range(2, max_digit + 1):
            if val not in val_to_reg:
                half = val // 2
                other = val - half
                reg = free_regs.pop(0)
                prog.append(["+", val_to_reg[half], val_to_reg[other], reg])
                val_to_reg[val] = reg

        # Step 3: Ensure `base` (a power of two) is in val_to_reg by doubling from the
        # largest power of two already present.
        if base not in val_to_reg:
            p = 1
            while (p << 1) <= base and (p << 1) in val_to_reg:
                p <<= 1
            while p < base:
                nxt = p << 1
                if nxt not in val_to_reg:
                    reg = free_regs.pop(0)
                    prog.append(["+", val_to_reg[p], val_to_reg[p], reg])
                    val_to_reg[nxt] = reg
                p = nxt

        # Step 4: Evaluate each remaining target via base-B Horner's method.
        acc_reg = free_regs.pop(0)
        base_reg = val_to_reg[base]
        for target, digits in target_digits:
            if target in val_to_reg:
                continue
            prog.append(["*", val_to_reg[digits[0]], base_reg, acc_reg])
            if digits[1] != 0:
                prog.append(["+", acc_reg, val_to_reg[digits[1]], acc_reg])
            for d in digits[2:]:
                prog.append(["*", acc_reg, base_reg, acc_reg])
                if d != 0:
                    prog.append(["+", acc_reg, val_to_reg[d], acc_reg])

        return prog
