"""
数学推理智能体

策略：
  1. 思维链引导 → 模型自规划、自检
  2. 多候选生成 → 验证投票 → 答案共识 → 选最优
  3. SymPy 符号执行 → 零 API 成本的计算验证
  4. 低置信度反思 → 验证不通过则纠错重答
  5. 多级答案提取 → 兜底永不为空
"""

from __future__ import annotations

import io
import re
import sys
from typing import Any, Dict, List, Tuple


# ============================================================
# Prompt（思维链引导 + 工具调用）
# ============================================================

POLICY_PROMPT = """你是一位数学专家。请解决以下数学问题。
You are a math expert. Solve the following problem.

请严格按以下步骤 / Follow these steps:
1. 分析：识别问题类型和关键条件 / Analyze problem type and key conditions
2. 规划：列出解题步骤 / Plan solution steps
3. 求解：逐步推导 / Solve step by step
4. 验证：检查结果是否合理。计算类题目请用 Python/SymPy 代码块验证 / Self-check. For computation problems, verify with a Python/SymPy code block:
   ```python
   import sympy as sp
   # your verification code here
   ```
5. 答案：将最终答案写入 \\boxed{答案} / Put final answer in \\boxed{answer}

答案格式 / Answer format：
- 数值/表达式: \\boxed{72}、\\boxed{-1/8}、\\boxed{x^2+1}
- 选择题: 只写选项字母 / letter only, \\boxed{C}
- 证明题: \\boxed{证毕} or \\boxed{Q.E.D.}"""

VERIFIER_PROMPT = """你是一个数学答案验证器。判断候选解答是否正确。
You are a math answer verifier. Judge whether the candidate solution correctly solves the problem.

题目 / Problem：
{problem}

候选解答 / Candidate Solution：
{candidate}

只输出一行 / Output EXACTLY one line:
VERDICT: A  (正确 / Correct)  或 / or   VERDICT: B  (错误 / Incorrect)"""

REFLECT_PROMPT = """之前的解答验证未通过。请修正。
The previous solution failed verification. Please correct it.

## 原题目 / Problem
{problem}

## 原解答 / Previous Solution
{old_solution}

## 问题 / Issues
{issues}

请重新给出完整正确的解答，用 \\boxed{{答案}} 标出最终结果。
Provide a complete corrected solution with \\boxed{{answer}}."""


# ============================================================
# ReasoningAgent
# ============================================================

class ReasoningAgent:
    """数学推理智能体

    平台约定：
      __init__(self, client, *args, **kwargs)
      solve(self, problem: str, metadata: dict) -> dict
    """

    def __init__(self, client: Any, **kwargs: Any) -> None:
        self.client = client
        self._thinking_ok = True

    # -- 主入口 --

    def solve(self, problem: str, metadata: Dict) -> Dict:
        idx = metadata.get("idx", 0)

        try:
            trace: List[Dict] = []

            # 1. 生成 3 个候选（思维链引导）
            candidates = self._generate(problem, trace)

            # 2. SymPy 验证（零 API 成本）
            sympy_results = self._sympy_verify_all(problem, candidates, trace)

            # 3. 模型验证投票
            scored = self._verify_all(problem, candidates, trace)

            # 4. 低分候选反思纠错
            scored = self._reflect_low(problem, scored, trace)

            # 5. 答案共识 → 选最优
            best = self._consensus(scored, trace)

            # 6. 最优仍低分 → 再反思一次
            if best["confidence_score"] < 1.0:
                best = self._reflect_one(problem, best, trace)

            trace.append({
                "step": "select_final_response",
                "content": {
                    "candidate_id": best["candidate_id"],
                    "confidence_score": round(best["confidence_score"], 3),
                },
            })

            answer = _extract(best["content"])
            return {
                "final_response": answer or best["content"].strip()[-500:] or "0",
                "trace": trace,
            }

        except Exception as exc:
            return {
                "final_response": _fallback(problem),
                "trace": [{"step": "error", "info": f"{type(exc).__name__}: {exc}"}],
            }

    # -- 候选生成 --

    def _generate(self, problem: str, trace: List[Dict]) -> List[str]:
        candidates = []
        for sample_id, temp in enumerate([0.0, 0.3, 0.6]):
            messages = [
                {"role": "system", "content": POLICY_PROMPT},
                {"role": "user", "content": f"题目：\n{problem}\n\n请按步骤解答。"},
            ]
            response = self._chat(messages, temperature=temp, max_tokens=8192,
                                  thinking=True)
            candidates.append(response)
            trace.append({
                "step": f"policy_call_{sample_id}",
                "content": {"candidate_id": sample_id, "response_chars": len(response)},
            })
        return candidates

    # -- SymPy 验证（零 API 成本） --

    def _sympy_verify_all(self, problem: str, candidates: List[str],
                          trace: List[Dict]) -> List[str]:
        results = []
        for cid, c in enumerate(candidates):
            report = _run_sympy_check(problem, c)
            results.append(report)
            if report:
                trace.append({
                    "step": f"sympy_{cid}",
                    "content": report[:500],
                })
        return results

    # -- 模型验证 --

    def _verify_all(self, problem: str, candidates: List[str],
                    trace: List[Dict]) -> List[Dict]:
        scored = []
        for cid, c in enumerate(candidates):
            conf, vt = self._verify_one(problem, c, cid)
            scored.append({
                "candidate_id": cid,
                "content": c,
                "confidence_score": conf,
            })
            trace.extend(vt)
        return scored

    def _verify_one(self, problem: str, candidate: str,
                    cid: int) -> Tuple[float, List[Dict]]:
        votes = []
        trace = []
        for vote_id in range(2):
            try:
                response = self._chat(
                    [{"role": "user", "content": VERIFIER_PROMPT.format(
                        problem=problem, candidate=candidate)}],
                    temperature=0.0, max_tokens=1024,
                )
                accepted = self._is_correct(response)
            except Exception:
                accepted = True
            votes.append(accepted)
            trace.append({
                "step": f"verifier_call_{cid}_{vote_id}",
                "content": {"candidate_id": cid, "vote_id": vote_id, "accepted": accepted},
            })
        return sum(votes) / len(votes), trace

    # -- 低分反思 --

    def _reflect_low(self, problem: str, scored: List[Dict],
                     trace: List[Dict]) -> List[Dict]:
        """对置信度 < 1.0 的候选进行反思纠错"""
        for s in scored:
            if s["confidence_score"] >= 1.0:
                continue
            s["content"] = self._reflect_one(problem, s, trace)["content"]
            # 重新验证
            new_conf, vt = self._verify_one(problem, s["content"], s["candidate_id"])
            s["confidence_score"] = new_conf
            trace.extend(vt)
        return scored

    def _reflect_one(self, problem: str, item: Dict,
                     trace: List[Dict]) -> Dict:
        """单个候选反思纠错"""
        issues = f"验证分数={item['confidence_score']}，可能存在问题"
        try:
            refined = self._chat(
                [{"role": "user", "content": REFLECT_PROMPT.format(
                    problem=problem,
                    old_solution=item["content"][-4000:],
                    issues=issues,
                )}],
                temperature=0.0, max_tokens=8192, thinking=True,
            )
            trace.append({
                "step": f"reflect_{item['candidate_id']}",
                "content": {"candidate_id": item["candidate_id"],
                            "response_chars": len(refined)},
            })
            item["content"] = refined
        except Exception:
            pass
        return item

    # -- 答案共识 --

    def _consensus(self, scored: List[Dict], trace: List[Dict]) -> Dict:
        answers: Dict[str, List[Dict]] = {}
        for s in scored:
            ans = _extract(s["content"])
            s["extracted_answer"] = ans
            if ans:
                answers.setdefault(ans, []).append(s)

        if answers:
            groups = sorted(answers.values(),
                            key=lambda g: (-len(g), -max(x["confidence_score"] for x in g)))
            best = max(groups[0], key=lambda x: x["confidence_score"])
            trace.append({
                "step": "consensus",
                "content": {
                    "groups": {a: len(g) for a, g in answers.items()},
                    "picked": best["extracted_answer"],
                },
            })
            return best

        return max(scored, key=lambda x: x["confidence_score"])

    # -- 判题 --

    @staticmethod
    def _is_correct(verdict: str) -> bool:
        m = re.findall(r"\bVERDICT\s*[:：]\s*([AB])", verdict, re.IGNORECASE)
        if m:
            return m[-1].upper() == "A"
        m = re.findall(r"^\s*([AB])\s*$", verdict, re.IGNORECASE | re.MULTILINE)
        if m:
            return m[-1].upper() == "A"
        return "INCORRECT" not in verdict.upper() and "CORRECT" in verdict.upper()

    # -- 底层调用 --

    def _chat(self, messages: List[Dict], temperature: float, max_tokens: int,
              thinking: bool = False) -> str:
        for use_thinking in (thinking, False):
            try:
                kwargs: Dict[str, Any] = {
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                if use_thinking and self._thinking_ok:
                    kwargs["thinking_mode"] = True
                response = self.client.chat(messages=messages, **kwargs)
                break
            except Exception:
                if not use_thinking or not self._thinking_ok:
                    raise
                self._thinking_ok = False
        return response if isinstance(response, str) else response.get("content", "")


# ============================================================
# SymPy 符号执行（零 API 成本的计算验证）
# ============================================================

def _run_sympy_check(problem: str, solution: str) -> str:
    """从解答中提取 Python/SymPy 代码块并执行，返回结果摘要"""
    text = f"{problem}\n{solution}"
    codes = []
    for m in re.finditer(r"```(?:python|sympy|py)?\s*\n(.*?)```", text, re.DOTALL):
        code = m.group(1).strip()
        if any(kw in code for kw in ["sympy", "sp.", "integrate", "diff", "solve",
                                       "Matrix", "simplify", "expand", "factor",
                                       "Symbol", "limit", "series", "import sympy"]):
            codes.append(code)

    if not codes:
        return ""

    results = []
    for i, code in enumerate(codes[:3]):
        r = _exec_sympy_safe(code)
        if r["success"] and r["stdout"].strip():
            results.append(f"[{i+1}] {r['stdout'].strip()[:200]}")
        elif not r["success"]:
            results.append(f"[{i+1}] ERR: {r.get('error','?')[:150]}")

    return "; ".join(results) if results else ""


def _exec_sympy_safe(code: str, timeout: int = 10) -> dict:
    """执行 SymPy 代码块，返回结果字典"""
    return _sympy_worker(code)


def _sympy_worker(code: str) -> dict:
    import sympy as sp
    cap_out, cap_err = io.StringIO(), io.StringIO()
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = cap_out, cap_err

    ns = {
        "sp": sp, "sympy": sp,
        "x": sp.Symbol("x"), "y": sp.Symbol("y"), "z": sp.Symbol("z"),
        "t": sp.Symbol("t"), "n": sp.Symbol("n", integer=True, positive=True),
        "oo": sp.oo, "pi": sp.pi, "E": sp.E, "I": sp.I,
        "exp": sp.exp, "log": sp.log, "sin": sp.sin, "cos": sp.cos,
        "tan": sp.tan, "sqrt": sp.sqrt,
        "solve": sp.solve, "integrate": sp.integrate, "diff": sp.diff,
        "limit": sp.limit, "series": sp.series, "Matrix": sp.Matrix,
        "simplify": sp.simplify, "expand": sp.expand, "factor": sp.factor,
        "apart": sp.apart, "together": sp.together,
        "dsolve": sp.dsolve, "Sum": sp.Sum, "Product": sp.Product,
        "latex": sp.latex, "N": sp.N, "Rational": sp.Rational,
        "Abs": sp.Abs,
    }

    try:
        exec(code, ns)
        result = {"success": True, "stdout": cap_out.getvalue(), "stderr": cap_err.getvalue()}
    except Exception as e:
        result = {"success": False, "error": f"{type(e).__name__}: {e}",
                   "stdout": cap_out.getvalue(), "stderr": cap_err.getvalue()}
    finally:
        sys.stdout, sys.stderr = old_out, old_err

    return result


# ============================================================
# 答案提取
# ============================================================

def _extract(text: str) -> str:
    if not text:
        return ""

    m = re.findall(r"\\boxed\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", text)
    if m:
        return _clean(m[-1].strip())

    for pat in [
        r"最终答案[：:]\s*(.+?)(?:\n|$)",
        r"答案[：:]\s*(.+?)(?:\n|$)",
        r"答案是\s*(.+?)(?:\n|$)",
        r"故选\s*(.+?)(?:\n|$)",
        r"应选\s*(.+?)(?:\n|$)",
        r"正确选项[是为：:]\s*(.+?)(?:\n|$)",
    ]:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return _clean(m.group(1).strip())

    eqs = re.findall(r"=\s*(-?\d+(?:/\d+)?(?:\.\d+)?)", text)
    if eqs:
        return eqs[-1].strip()

    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    skip = {"证毕", "Q.E.D.", "QED", "证明完毕", "解答完毕"}
    for line in reversed(lines):
        if line in skip or line.startswith("#") or line.startswith("---"):
            continue
        if len(line) < 200:
            return _clean(line)

    return ""


def _clean(ans: str) -> str:
    try:
        ans = ans.strip()
        ans = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"\1/\2", ans)
        ans = re.sub(r"\\(?:text|math|mathbf|mathit|mathrm|mathbb|mathcal|mathfrak)[a-z]*\{([^}]*)\}", r"\1", ans)
        ans = ans.replace("$", "").replace("\\", "")
        ans = ans.strip(" .,;:，。；：、")
        ans = re.sub(r"\s+", " ", ans).strip()
        # 去掉数学表达式中的多余空格：(4/7, 3/7) → (4/7,3/7)
        ans = re.sub(r"\(\s*(.+?)\s*\)", r"(\1)", ans)
        ans = re.sub(r",\s+", ",", ans)
        return ans
    except Exception:
        return ans.strip()


def _fallback(problem: str) -> str:
    nums = re.findall(r"-?\d+(?:/\d+)?(?:\.\d+)?", problem)
    return nums[-1] if nums else "0"
