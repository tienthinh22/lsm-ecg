"""One job of the plan."""
import dataclasses


@dataclasses.dataclass
class Job:
    identifier: str     # ID, used for things like file naming and loggings and identifying
    share: str          # "k/N", "ALL" (one machine), or "ANY" (any machine, up for grabs)
    priority: float     # lower first
    run: object         # the function of the job. It is set None when it is a stand-in for future jobs (the mangager skips it), just so the final reporter doesn't declare everything is finished
    needs: list = dataclasses.field(default_factory = list)          # jobs that must be done
    needsFiles: list = dataclasses.field(default_factory = list)     # files that must be on this machine (liquid states)
    usesGPU: bool = True