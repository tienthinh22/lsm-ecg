"""The results of the checks of one process: checks/check_<share>.json (a GPU worker's: check_<share>_w<k>.json)."""
from lsm_ecg.environment import environment


class CheckResults:
    """The process's check file.

    Every record reads the file again before writing it, so several CheckResults of one process (the checks make
    their own when none is passed) never overwrite each other's results.

    Use it as checkResults.record(name, passed, ...): one entry per check, logged as PASS, FAIL, not applicable or
    reported.

    Contract:
        Guarantees: an entry's "ok" is True, False or None (not applicable, or a measurement); a later record of the
            same name replaces it.
        Thread safety: one thread; different processes write different files."""

    def __init__(self, context):
        """The process's check file and what it holds already."""
        self.context = context
        self.path = context.settings.path("checks", f"check_{context.settings.workerTag}.json")
        self.resultOfCheck = environment.loadJSON(self.path, {}) or {}

    def record(self, name, passed, report = False, **information):
        """passed True / False / None (not applicable); report=True: a measurement, not pass / fail."""
        self.resultOfCheck = environment.loadJSON(self.path, {}) or {}
        self.resultOfCheck[name] = {
            "ok": None if (passed is None or report) else bool(passed),
            **({"report": True} if report else {}),
            "session": self.context.tag,
            **information
        }
        environment.saveJSON(self.resultOfCheck, self.path)
        verdict = (
            "reported" if report
            else {True: "PASS", False: "FAIL", None: "not applicable"}[None if passed is None else bool(passed)]
        )
        environment.log(
            f"  check {name}: {verdict}"
            + "".join(f", {key} {value}" for key, value in information.items() if not isinstance(value, (list, dict)))
        )
        return passed
