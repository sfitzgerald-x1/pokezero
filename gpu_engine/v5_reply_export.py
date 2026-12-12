"""Atomic export of a completed, selected reply fit for one opponent type.

The only input route is a completed generation pinned by digest. The export
binds that generation, its fit identity (dataset, consumed manifest and store),
the base checkpoint, the calculator declaration with its qualification, and the
independently selected serving implementation. A diagnostic fit exports only
for diagnostic serving; generic fit receipts never qualify registered serving.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import tempfile

from . import v5_reply_augmentation as augmentation
from . import v5_reply_contract as c
from . import v5_reply_model as model_io
from . import v5_reply_serving as serving_io
from . import v5_reply_train as training

require = model_io.require


def export(run, out, *, generation_sha256, checkpoint, checkpoint_sha256, dataset_sha256, store_sha256,
           manifest_sha256, category_vocabulary_sha256, qualification_sha256, calculator, serving, opponent_type,
           purpose):
    """Publish ``out`` atomically and return a detached receipt with its digest."""
    import torch
    for pin in (generation_sha256, checkpoint_sha256, dataset_sha256, store_sha256, manifest_sha256):
        c.digest(pin)
    require(purpose in serving_io.PURPOSES, 'explicit export purpose required')
    require(opponent_type in model_io.TYPES, 'explicit exported opponent type required')
    out = Path(out)
    require(not out.exists(), 'export target already exists')
    document, selected, _ = training.selected_state(run, generation_sha256=generation_sha256)
    signature = document['signature']; fit = signature['fit']
    require(fit['dataset_sha256'] == dataset_sha256 and fit['store_sha256'] == store_sha256
            and fit['manifest_sha256'] == manifest_sha256, 'fit dataset or store identity differs from its pins')
    require(signature['base']['checkpoint_sha256'] == checkpoint_sha256, 'fit base checkpoint differs')
    require(calculator == signature['calculator'], 'export calculator declaration differs from the fit')
    c.digest(category_vocabulary_sha256)
    require(signature['namespace']['category_vocabulary_sha256'] == category_vocabulary_sha256,
            'store category namespace differs from its pin')
    if calculator['declaration'] is None:
        require(qualification_sha256 is None, 'calculator-off export cannot name a qualification')
    else:
        require(c.digest(qualification_sha256) == calculator['qualification_sha256'],
                'calculator qualification differs from the external pin')
    require(purpose == signature['mode'], 'a diagnostic fit exports only for diagnostic serving')
    serving_io.check_calculator(calculator, serving, purpose)
    installed = serving_io.declaration(precision=serving['precision'],
                                       calculator_executable_sha256=serving['calculator_executable_sha256'],
                                       qualified_serving_sha256=serving['qualified_serving_sha256'])
    require(installed == serving, 'installed serving implementation differs from the selected one')
    fitting = document['fitting']
    require(signature['bench_augmentation'] == augmentation.POLICY and fitting['steps'] > 0
            and fitting['bench_shuffle_updates'] == fitting['steps'], 'completed bench-augmented fit required')
    base, payload, description = model_io.load_base(checkpoint, expected_sha256=checkpoint_sha256,
        arm_name=signature['arm']['name'], calculator=calculator['declaration'], mode=signature['mode'])
    require(c.canonical(description) == c.canonical(signature['base']), 'base description differs from the fit')
    require(all(description[k] == signature['namespace'][k] for k in training.NAMESPACE_KEYS),
            'exported model namespace differs from the store namespace')
    reply = model_io.build(base, typed=signature['typed'])
    reply.load_state_dict(selected['model'], strict=True)
    reply.eval()
    torch.set_grad_enabled(False)
    try:
        declaration = dict(schema=model_io.REPLY_SCHEMA, purpose=purpose, policy_only=True, view='b',
            gender_blind=True, bench_shuffled=True, opponent_type=opponent_type, typed=signature['typed'],
            arm=signature['arm']['name'], mode=signature['mode'], calculator_attached=description['calculator_attached'])
        out.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix='.reply-export-', dir=out.parent))
        try:
            staged = staging/'complete'
            written = model_io.write_inference(reply, payload, staged,
                opponent_type=model_io.TYPES.index(opponent_type), declaration=declaration,
                calculator_attached=description['calculator_attached'])
            receipt = dict(schema=serving_io.EXPORT_SCHEMA, purpose=purpose, generation_sha256=generation_sha256,
                signature_sha256=document['signature_sha256'], fit=fit, base_checkpoint_sha256=checkpoint_sha256,
                arm=signature['arm']['name'], mode=signature['mode'], opponent_type=opponent_type,
                selected=document['best'], calculator=calculator, serving=serving, reply=declaration,
                checkpoint_sha256=written['checkpoint_sha256'], archive_sha256=written['archive_sha256'],
                category_vocabulary_sha256=description['category_vocabulary_sha256'],
                category_vocab_size=description['category_vocab_size'],
                label_vocabulary_sha256=description['label_vocabulary_sha256'])
            raw = c.canonical(receipt)
            (staged/'export.json').write_bytes(raw)
            require(not out.exists(), 'export target already exists')
            staged.rename(out)
            training._fsync_directory(out.parent)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    finally:
        torch.set_grad_enabled(True)
    return dict(export_sha256=model_io.sha_bytes(raw), receipt=c.document(raw))
