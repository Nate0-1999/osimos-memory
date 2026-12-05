"""Keep each owner's prompt edits across changes to the shipped defaults."""

from alembic import op

revision = "0036"
down_revision = "0035"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE agent_prompt_edit (
            event_uid text PRIMARY KEY, principal_id text NOT NULL, prompt_id text NOT NULL,
            wording text, base_hash text NOT NULL,
            changed_at timestamptz NOT NULL DEFAULT clock_timestamp()
        )
    """)
    op.execute("""
        CREATE INDEX agent_prompt_latest ON agent_prompt_edit
        (principal_id, prompt_id, changed_at DESC, event_uid DESC)
    """)
    op.execute("""
        CREATE TRIGGER agent_prompt_append_only BEFORE UPDATE OR DELETE ON agent_prompt_edit
        FOR EACH ROW EXECUTE FUNCTION nocturne_refuse_curator_history_change()
    """)


def downgrade() -> None:
    op.execute("DROP TABLE agent_prompt_edit")
