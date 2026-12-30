"""A page in the browser that shows and edits structures and runs workflows, and the
workflows without it.

    python -m srxnkit.studio [folder]                 the page (:mod:`~srxnkit.studio.server`)
    python -m srxnkit.studio.runner workflow.json     one workflow, no browser

:mod:`~srxnkit.studio.edits` changes plain structures, :mod:`~srxnkit.studio.workflow` says
what a workflow may hold, :mod:`~srxnkit.studio.tasks` and :mod:`~srxnkit.studio.network` do
its steps with what :mod:`~srxnkit.studio.files` gives them, and :mod:`~srxnkit.studio.jobs`
runs workflows in the background.  It is beside the layers: none of them imports it.
"""
