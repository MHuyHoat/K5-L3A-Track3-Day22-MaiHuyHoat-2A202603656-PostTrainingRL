"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_num(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c và k phải là int.")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Yêu cầu 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b và families phải là dict.")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("a, b và families phải khác rỗng và có cùng tập khóa.")
    if not _is_int(iters) or iters <= 0:
        raise ValueError("iters phải là int dương.")
    if not _is_int(seed):
        raise ValueError("seed phải là int.")

    by_family: dict[str, list[str]] = defaultdict(list)
    deltas: dict[str, float] = {}
    for task_id in sorted(a):
        if not _is_nonempty_str(task_id):
            raise ValueError("Mỗi ID phải là str khác rỗng.")
        va, vb, fam = a[task_id], b[task_id], families[task_id]
        if not (_is_finite_num(va) and _is_finite_num(vb)):
            raise ValueError(f"Giá trị của {task_id} phải là số hữu hạn.")
        if not _is_nonempty_str(fam):
            raise ValueError(f"Tên họ của {task_id} phải là str khác rỗng.")
        deltas[task_id] = float(va) - float(vb)
        by_family[fam].append(task_id)

    family_deltas = [
        [deltas[task_id] for task_id in by_family[fam]]
        for fam in sorted(by_family)
    ]
    n_total = len(deltas)
    point_estimate = float(sum(deltas.values()) / n_total)

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        sample_sum = 0.0
        for grp in family_deltas:
            m = len(grp)
            for _ in range(m):
                sample_sum += grp[rng.randrange(m)]
        boot_means.append(sample_sum / n_total)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (point_estimate, float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if isinstance(k_list, (str, bytes, dict)):
        raise ValueError("k_list phải là dãy số nguyên dương.")
    try:
        ks = list(k_list)
    except TypeError as exc:
        raise ValueError("k_list phải là dãy số nguyên dương.") from exc
    if not ks or not all(_is_int(k) and k > 0 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("k_list phải gồm các int dương duy nhất.")
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}

    grouped: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    pair_families: dict[tuple[str, str], str] = {}
    seen_samples: dict[tuple[str, str], set[int]] = defaultdict(set)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family, id phải là str khác rỗng.")
        if not (_is_int(sample_idx) and sample_idx >= 0):
            raise ValueError("sample_idx phải là int không âm.")
        if not (_is_int(length) and length >= 0):
            raise ValueError("length phải là int không âm.")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, truncated phải là bool.")
        if not (_is_int(correct) and correct in (0, 1)):
            raise ValueError("correct phải là int 0 hoặc 1.")

        pair = (ckpt, task_id)
        if pair in pair_families and pair_families[pair] != fam:
            raise ValueError(f"Cặp {pair} có nhiều hơn một family.")
        pair_families[pair] = fam
        if sample_idx in seen_samples[pair]:
            raise ValueError(f"Trùng sample_idx {sample_idx} ở cặp {pair}.")
        seen_samples[pair].add(sample_idx)
        grouped[ckpt][task_id].append(row)

    max_k = max(ks)

    def _compute_stats(task_map: dict[str, list[dict]]) -> dict[str, float]:
        all_rows = [r for task_rows in task_map.values() for r in task_rows]
        n_tasks = len(task_map)
        stats: dict[str, float] = {}
        for k in ks:
            pass_sum = 0.0
            for task_rows in task_map.values():
                sampled = [r for r in task_rows if not r["greedy"]]
                n_s = len(sampled)
                c_s = sum(r["correct"] for r in sampled)
                pass_sum += pass_at_k(n_s, c_s, k)
            stats[f"pass_at_{k}"] = float(pass_sum / n_tasks)

        greedy_rows = [r for r in all_rows if r["greedy"]]
        stats["greedy_accuracy"] = float(sum(r["correct"] for r in greedy_rows) / len(greedy_rows))
        stats["format_rate"] = float(sum(1 for r in all_rows if r["formatted"]) / len(all_rows))
        stats["truncation_rate"] = float(sum(1 for r in all_rows if r["truncated"]) / len(all_rows))
        stats["mean_length"] = float(sum(r["length"] for r in all_rows) / len(all_rows))
        return stats

    summary: dict[str, dict] = {}
    for ckpt in sorted(grouped):
        tasks_in_ckpt = grouped[ckpt]
        by_family: dict[str, dict[str, list[dict]]] = defaultdict(dict)
        for task_id, task_rows in tasks_in_ckpt.items():
            sampled_count = sum(1 for r in task_rows if not r["greedy"])
            greedy_count = sum(1 for r in task_rows if r["greedy"])
            if sampled_count < 1 or greedy_count != 1:
                raise ValueError(f"Cặp {(ckpt, task_id)} cần ít nhất 1 mẫu thường và đúng 1 greedy.")
            if max_k > sampled_count:
                raise ValueError(f"k={max_k} vượt quá số mẫu thường {sampled_count} ở {(ckpt, task_id)}.")
            fam = pair_families[(ckpt, task_id)]
            by_family[fam][task_id] = task_rows

        ckpt_entry = _compute_stats(tasks_in_ckpt)
        ckpt_entry["by_family"] = {
            fam: _compute_stats(by_family[fam])
            for fam in sorted(by_family)
        }
        summary[ckpt] = ckpt_entry

    return summary
