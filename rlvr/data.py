"""Split tasks and calibrate offline group sampling."""

import json
import math

from .prompting import prompt_hash

_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}
_ASCII_DIGITS = frozenset("0123456789")


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("Biểu thức phải là str.")

    length = len(expr)
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < length and expr[pos].isspace():
            pos += 1

    def parse_expr() -> str:
        node = parse_term()
        while True:
            skip_ws()
            if pos < length and expr[pos] in "+-":
                op = expr[pos]
                pos_advance()
                right = parse_term()
                if op == "+":
                    left_s, right_s = sorted((node, right))
                    node = f"({left_s}+{right_s})"
                else:
                    node = f"({node}-{right})"
            else:
                break
        return node

    def pos_advance() -> None:
        nonlocal pos
        pos += 1

    def parse_term() -> str:
        node = parse_factor()
        while True:
            skip_ws()
            if pos < length and expr[pos] == "*":
                pos_advance()
                right = parse_factor()
                left_s, right_s = sorted((node, right))
                node = f"({left_s}*{right_s})"
            else:
                break
        return node

    def parse_factor() -> str:
        nonlocal pos
        skip_ws()
        if pos >= length:
            raise ValueError("Thiếu toán hạng trong biểu thức.")
        ch = expr[pos]
        if ch == "(":
            pos += 1
            inner = parse_expr()
            skip_ws()
            if pos >= length or expr[pos] != ")":
                raise ValueError("Thiếu ngoặc đóng.")
            pos += 1
            return inner
        start = pos
        if ch == "-":
            if pos + 1 >= length or expr[pos + 1] not in _ASCII_DIGITS:
                raise ValueError("Dấu âm phải đứng liền trước chữ số ASCII.")
            pos += 1
        elif ch not in _ASCII_DIGITS:
            raise ValueError(f"Ký tự không hợp lệ trong biểu thức: {ch!r}")
        while pos < length and expr[pos] in _ASCII_DIGITS:
            pos += 1
        return str(int(expr[start:pos]))

    result = parse_expr()
    skip_ws()
    if pos != length:
        raise ValueError(f"Cú pháp biểu thức dư ở vị trí {pos}.")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(heldout_families, (tuple, list, set, frozenset)) or not all(
        _is_nonempty_str(f) for f in heldout_families
    ):
        raise ValueError("heldout_families không hợp lệ.")
    heldout_set = set(heldout_families)

    validated = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi bài toán phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        orig_split = row.get("split")
        if not _is_nonempty_str(task_id) or not _is_nonempty_str(family):
            raise ValueError("Thiếu id hoặc family hợp lệ.")
        if orig_split not in _SPLIT_PRIORITY:
            raise ValueError(f"Split không hợp lệ: {orig_split!r}")
        if not isinstance(prompt, list) or not all(isinstance(msg, dict) for msg in prompt):
            raise ValueError("prompt phải là danh sách message dict.")
        try:
            fp = expr_fingerprint(expr)
            p_hash = prompt_hash(prompt)
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Dữ liệu bài {task_id} không hợp lệ: {exc}") from exc

        target_split = "heldout" if family in heldout_set else orig_split
        if family not in heldout_set and target_split == "heldout":
            raise ValueError(f"Họ {family} không thuộc heldout_families nhưng có split heldout.")

        validated.append((
            (task_id, _SPLIT_PRIORITY[target_split], canonical_json),
            row,
            target_split,
            task_id,
            p_hash,
            fp,
        ))

    validated.sort(key=lambda item: item[0])

    splits: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for _, row, target_split, task_id, p_hash, fp in validated:
        if task_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        splits[target_split].append(row)

    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if not _is_finite_number(p) or not (0.0 <= float(p) <= 1.0):
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là số nguyên >= 1.")
    p_f = float(p)
    if G == 1 or p_f == 0.0 or p_f == 1.0:
        return 1.0
    return float((p_f ** G) + ((1.0 - p_f) ** G))


def _validate_passrates(passrates: list[dict]) -> dict[str, dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    by_id: dict[str, dict] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not _is_nonempty_str(task_id) or not _is_nonempty_str(family):
            raise ValueError("Thiếu id hoặc family hợp lệ trong passrates.")
        if task_id in by_id:
            raise ValueError(f"ID bị trùng trong passrates: {task_id}")
        if not _is_int(c) or not (0 <= c <= 8):
            raise ValueError(f"Giá trị c không hợp lệ cho {task_id}: {c!r}")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError(f"Giá trị n phải bằng 8 cho {task_id}.")
        by_id[task_id] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là số nguyên không âm.")
    if not _is_int(lo) or not _is_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo và hi phải là số nguyên thỏa 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")

    _validate_passrates(passrates)
    eligible = [row for row in passrates if lo <= row["c"] <= hi]
    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, cần {n}.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    buckets: dict[str, list[str]] = {}
    for row in eligible:
        buckets.setdefault(row["family"], []).append(row["id"])
    families = sorted(buckets)
    indices = {fam: 0 for fam in families}
    selected: list[str] = []
    while len(selected) < n:
        progressed = False
        for fam in families:
            idx = indices[fam]
            if idx < len(buckets[fam]):
                selected.append(buckets[fam][idx])
                indices[fam] = idx + 1
                progressed = True
                if len(selected) == n:
                    break
        if not progressed:
            break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là số nguyên >= 1.")
    by_id = _validate_passrates(passrates)
    if not isinstance(ids, list):
        raise ValueError("ids phải là list.")
    seen: set[str] = set()
    for task_id in ids:
        if not _is_nonempty_str(task_id) or task_id in seen or task_id not in by_id:
            raise ValueError(f"ID không hợp lệ, bị lặp hoặc thiếu trong passrates: {task_id!r}")
        seen.add(task_id)
    if not ids:
        return 0.0
    total = sum(zero_std_prob(by_id[task_id]["c"] / 8.0, G) for task_id in ids)
    return float(total / len(ids))
