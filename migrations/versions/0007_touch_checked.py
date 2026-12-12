"""Record when a person checked a touch."""

import sqlalchemy as sa
from alembic import op

revision = "0007_touch_checked"
down_revision = "0006_checked_grade"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("touches", sa.Column("checked_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    op.drop_column("touches", "checked_at")
