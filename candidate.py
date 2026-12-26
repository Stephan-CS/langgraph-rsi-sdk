"""CoSens public API only. Verify cloud and local results the same way."""
from cosens.rsi import NotFound


class ReceiptError(RuntimeError):
    """A local conflict or an inconsistent response. No blind resubmission."""


def inspect_run(client, execution_id, *, rubrics=False):
    """Read only the published version from this execution, never a later 'active'."""
    run = client.execution_get(execution_id)
    if run.get("id") != execution_id:
        raise ReceiptError("返回的执行 ID 不匹配")
    result = run.get("result") or {}
    rid, vid = run.get("recipe_id"), run.get("recipe_version_id")
    answered = run.get("answers") or {}
    pending = [q for q in run.get("questions") or []
               if f"{q.get('id')}:{q.get('revision')}" not in answered]
    report = dict(execution_id=execution_id, status=run["status"], stage=run.get("stage"),
                  questions=pending, progress_percent=run.get("progress_percent"),
                  published=result.get("published") is True, provisional=result.get("provisional") is True,
                  recipe_id=rid, recipe_version_id=vid, test_status=result.get("test_status"),
                  learning_decision=result.get("learning_decision"),
                  score=result.get("score"), recipe=None, rubrics=None,
                  error_code=(run.get("error") or {}).get("code"))
    if (report["status"] != "completed" or not report["published"] or report["provisional"]
            or report["questions"] or report["test_status"] != "passed"
            or report["learning_decision"] not in (None, "promote")
            or result.get("provisional", False) is not False or run.get("error")):
        return report
    if not rid or not vid:
        raise ReceiptError("已发布回执缺少 Recipe 或精确版本 ID")
    doc = client.recipe_get(rid, version=vid)
    selected = doc.get("selected_version") or {}
    if doc.get("id") != rid or selected.get("id") != vid:
        raise ReceiptError("实际返回的 Recipe 或版本不匹配")
    report["active_version_id"] = doc.get("active_version_id")
    report["archived"] = bool(selected.get("archived") or selected.get("archived_at")
                              or selected.get("status") == "archived" or doc.get("archived_at"))
    if report["archived"]:
        return report
    content = selected["content"]
    if any(not isinstance(content.get(k), str) or not content[k].strip()
           for k in ("name", "description", "instructions")):
        raise ReceiptError("已发布版本缺少可复用文本")
    report["recipe"] = dict(id=rid, version=vid, name=content["name"],
                            description=content["description"], instructions=content["instructions"])
    if rubrics:
        try:
            report["rubrics"] = client.rubrics_get(rid, recipe_version_id=vid)
        except NotFound:
            report["rubrics_unavailable"] = True
    return report
