"""Review glossary names in a workspace and retain the findings with the job."""

from dataclasses import asdict


ICON = "FIND_IN_PAGE"
DOWNLOADING = "Downloading the named-entity model (NER)"


def run(ctx):
    import glossary_name_check as checker

    params = ctx.params
    folders = ctx.inputs
    output_file = params.get("output_file")
    ctx.phase("Checking glossary names")
    downloading = False

    def on_download(report):
        nonlocal downloading
        if not downloading:
            ctx.phase(DOWNLOADING)
            downloading = True
        ctx.host.emit("progress", label=DOWNLOADING,
                      completed=int(100 * report.fraction) if report.fraction is not None else 0,
                      total=100 if report.fraction is not None else 0)

    ner = checker.resolve_ner(ctx.log, progress=on_download, cancel=ctx.stop_requested, retry=True)
    workers = checker.chapter_workers(ner, chosen=int(params.get("workers") or 0))
    reviews = []
    for index, folder in enumerate(folders, 1):
        if ctx.stop_requested():
            reviews.append(asdict(checker.FolderReview(folder=folder, stopped=True)))
            continue
        label = "Checking glossary names" + (f" ({index} of {len(folders)})" if len(folders) > 1 else "")
        ctx.phase(label)
        ctx.host.emit("progress", label=label, completed=0, total=0)

        def on_chapter(done, total):
            ctx.host.emit("progress", label=label, completed=done + 1, total=total)

        result = checker.review_folder(folder, params["scope"], stop=ctx.stop_requested, ner=ner,
                                       progress=on_chapter, workers=workers, settings=params.get("layers"),
                                       selected_files=[output_file] if output_file else None,
                                       progress_path=params.get("progress_path"))
        reviews.append(asdict(result))
    # a stopped check keeps the names it found; the review says it stopped early (STOPPED_EARLY)
    if any(row["chapters"] for row in reviews) or not ctx.stop_requested():
        ctx.set_result(glossary_name_reviews=reviews)
    if not ctx.stop_requested():
        ctx.phase("Glossary names checked")


def load_reviews(records):
    from glossary_name_check import ChapterResult, Finding, FolderReview

    return [FolderReview(folder=row["folder"], glossary_path=row["glossary_path"], problem=row["problem"],
                         stopped=bool(row.get("stopped")),
                         chapters=[ChapterResult(chapter["output_file"],
                                                 [Finding(**finding) for finding in chapter["findings"]])
                                   for chapter in row["chapters"]]) for row in records]


KINDS = {"glossary_names": {"verb": "Checking glossary names", "icon": ICON, "stop_kind": "translation", "run": run}}
