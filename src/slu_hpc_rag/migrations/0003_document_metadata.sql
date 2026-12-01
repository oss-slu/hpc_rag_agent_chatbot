-- Page details for citations and filtering, filled in by `make refresh`.
--
-- The columns are nullable so this also applies to a database that already
-- has documents; every refresh rewrites all rows with them set.

ALTER TABLE documents
    ADD COLUMN title        text,
    ADD COLUMN source       text CHECK (source IN ('libra', 'slurm')),
    ADD COLUMN retrieved_at timestamptz;               -- when the snapshot fetched the page
