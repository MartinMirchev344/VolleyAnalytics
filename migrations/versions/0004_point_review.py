"""Record the team a match follows and keep a model grade that a review changed."""

import sqlalchemy as sa
from alembic import op

revision = "0004_point_review"
down_revision = "0003_match_stats"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("matches", sa.Column("followed_side", sa.String(4), nullable=True))
    op.create_check_constraint(
        "ck_matches_valid_followed_side",
        "matches",
        "followed_side IS NULL OR followed_side IN ('home', 'away')",
    )
    op.add_column("touches", sa.Column("model_grade", sa.String(16), nullable=True))


def downgrade() -> None:
    op.drop_column("touches", "model_grade")
    op.drop_constraint("ck_matches_valid_followed_side", "matches", type_="check")
    op.drop_column("matches", "followed_side")
