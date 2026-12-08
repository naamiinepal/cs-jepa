"""Memory bank of per-sweep target projections, and the leave-one-sweep-out
patient prototypes read from it.

Paper reference: Methodology -> "Leave-One-Sweep-Out Prototype" and
"Prototype Memory Bank".

Why a bank at all: the target for a sweep is the mean projection of the *other*
sweeps of the same patient, but training batches are shuffled, so a patient's
sibling sweeps almost never co-occur in a mini-batch. Re-encoding them on the
fly would multiply the cost of every step. Instead each sweep's EMA-branch
projection is written to the bank when it is encoded, and prototypes are read
back from it.

Freshness: every sweep is encoded exactly once per epoch, so the bank is fully
populated by the end of epoch 0 and any entry read afterwards is at most one
epoch stale. Under the slow EMA schedule (tau: 0.996 -> 1.0) the target branch
barely moves over one epoch, so this staleness is benign. ``L_align`` is held
off for the first ``cross_sweep_align_start_epoch`` epochs so the bank is full
and its entries have matured before they are used as targets.

Entries are detached and stored on CPU: one fp32 vector of 256 floats per sweep
is ~1 KB, so tens of thousands of sweeps cost well under 100 MB of host RAM.
"""

import torch


class PrototypeBank:
    """``patient_id -> {clip_uid: (sweep_id, z_target)}``, one detached CPU vector per clip."""

    def __init__(self):
        self._bank = {}

    def __len__(self):
        return sum(len(v) for v in self._bank.values())

    @property
    def num_patients(self):
        return len(self._bank)

    def write(self, meta, z_target):
        """Overwrite each sample's entry with its current EMA-branch projection.

        Writing happens *before* reading within a step, so any sibling that
        happens to be in the same batch contributes a fresh vector rather than
        last epoch's.

        Args:
            meta: collated metadata dict with list-valued ``patient_id``,
                ``sweep_id`` and ``clip_uid`` entries.
            z_target: ``[B, z_dim]`` EMA projections (detached internally).
        """
        z = z_target.detach().to("cpu")
        patients, sweeps, uids = meta["patient_id"], meta["sweep_id"], meta["clip_uid"]
        for i in range(len(patients)):
            self._bank.setdefault(patients[i], {})[uids[i]] = (sweeps[i], z[i].clone())

    def prototypes(self, meta, device):
        """Build the leave-one-sweep-out prototype for each sample in the batch.

        For sample ``(p, t)`` the prototype is the mean bank vector over all
        clips of patient ``p`` whose sweep differs from ``t``. Excluding the
        sweep itself is what makes the task non-trivial: the model cannot
        satisfy it by reproducing its own input, only by recovering what the
        sweeps share. Averaging over the siblings additionally denoises the
        target into a stable patient-level anchor.

        Samples whose patient has no sibling sweep yet (early in epoch 0, or a
        patient with a single sweep) are skipped rather than given a degenerate
        target.

        Returns:
            ``(proto, valid_idx)``: ``[V, z_dim]`` prototypes on ``device`` and
            the ``[V]`` batch positions they belong to. ``(None, empty)`` when
            no sample in the batch has a usable prototype.
        """
        patients, sweeps = meta["patient_id"], meta["sweep_id"]
        protos, valid = [], []
        for i in range(len(patients)):
            entries = self._bank.get(patients[i], {})
            siblings = [vec for (sweep, vec) in entries.values() if sweep != sweeps[i]]
            if siblings:
                protos.append(torch.stack(siblings, 0).mean(0))
                valid.append(i)
        if not valid:
            return None, torch.empty(0, dtype=torch.long, device=device)
        return (torch.stack(protos, 0).to(device),
                torch.tensor(valid, dtype=torch.long, device=device))

    def state_dict(self):
        return self._bank

    def load_state_dict(self, state):
        self._bank = state
