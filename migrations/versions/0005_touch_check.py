"""Keep a model skill that a person corrected."""

import sqlalchemy as sa
from alembic import op

revision = "0005_touch_check"
down_revision = "0004_point_review"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("touches", sa.Column("model_skill", sa.String(16), nullable=True))
    op.create_check_constraint(
        "ck_touches_valid_model_skill",
        "touches",
        "model_skill IS NULL OR model_skill IN "
        "('serve', 'reception', 'set', 'attack', 'block', 'dig', 'freeball')",
    )


def downgrade() -> None:
    op.drop_constraint("ck_touches_valid_model_skill", "touches", type_="check")
    op.drop_column("touches", "model_skill")
