"""Keep a grade a person gave a touch."""

import sqlalchemy as sa
from alembic import op

revision = "0006_checked_grade"
down_revision = "0005_touch_check"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("touches", sa.Column("checked_grade", sa.String(16), nullable=True))
    op.create_check_constraint(
        "ck_touches_valid_checked_grade",
        "touches",
        "checked_grade IS NULL"
        " OR (skill = 'reception' AND checked_grade IN ('perfect', 'positive', 'ok', 'poor'))"
        " OR (skill IN ('set', 'dig', 'freeball') AND checked_grade IN ('good', 'poor'))"
        " OR (skill = 'attack' AND checked_grade = 'in_play')"
        " OR (skill = 'block' AND checked_grade = 'touch')",
    )


def downgrade() -> None:
    op.drop_constraint("ck_touches_valid_checked_grade", "touches", type_="check")
    op.drop_column("touches", "checked_grade")
