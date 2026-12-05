"""Preserve the host session and turn supplied on prepare."""

from alembic import op

revision = "0035"
down_revision = "0034"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE thread ADD COLUMN external_session_id text")
    op.execute("ALTER TABLE injection_event ADD COLUMN host_turn_id text")


def downgrade() -> None:
    op.execute("ALTER TABLE injection_event DROP COLUMN host_turn_id")
    op.execute("ALTER TABLE thread DROP COLUMN external_session_id")
