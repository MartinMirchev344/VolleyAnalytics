"""Give every team, player, match and video an organization (one club account).

Existing records go into the "Local" organization. A match's teams and a video's match
must belong to the match's own organization, so records of two clubs can never be
linked. Team names and video hashes are unique within an organization, not overall.
"""

import sqlalchemy as sa
from alembic import op

revision = "0008_organizations"
down_revision = "0007_touch_checked"
branch_labels = None
depends_on = None

LOCAL = "00000000-0000-0000-0000-000000000001"
OWNED = ("teams", "players", "matches", "videos")


def upgrade() -> None:
    op.create_table(
        "organizations",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("id", name="pk_organizations"),
    )
    op.execute(f"INSERT INTO organizations (id, name) VALUES ('{LOCAL}', 'Local')")
    for table in OWNED:
        op.add_column(table, sa.Column("organization_id", sa.Uuid(), nullable=True))
        op.execute(f"UPDATE {table} SET organization_id = '{LOCAL}'")
        op.alter_column(table, "organization_id", nullable=False)
        op.create_foreign_key(
            f"fk_{table}_organization_id_organizations",
            table,
            "organizations",
            ["organization_id"],
            ["id"],
        )
        op.create_index(f"ix_{table}_organization_id", table, ["organization_id"])

    op.drop_constraint("uq_teams_name", "teams", type_="unique")
    op.create_unique_constraint("uq_teams_organization_name", "teams", ["organization_id", "name"])
    op.create_unique_constraint("uq_teams_identity", "teams", ["id", "organization_id"])
    op.create_unique_constraint("uq_matches_identity", "matches", ["id", "organization_id"])
    for column in ("home_team_id", "away_team_id"):
        op.drop_constraint(f"fk_matches_{column}_teams", "matches", type_="foreignkey")
        op.create_foreign_key(
            f"fk_matches_{column}_teams",
            "matches",
            "teams",
            [column, "organization_id"],
            ["id", "organization_id"],
        )
    op.drop_constraint("fk_videos_match_id_matches", "videos", type_="foreignkey")
    op.create_foreign_key(
        "fk_videos_match_id_matches",
        "videos",
        "matches",
        ["match_id", "organization_id"],
        ["id", "organization_id"],
    )
    op.drop_constraint("uq_videos_sha256", "videos", type_="unique")
    op.create_unique_constraint(
        "uq_videos_organization_sha256", "videos", ["organization_id", "sha256"]
    )


def downgrade() -> None:
    others = op.get_bind().scalar(
        sa.text("SELECT count(*) FROM organizations WHERE id <> :id"), {"id": LOCAL}
    )
    if others:
        raise RuntimeError(
            "Other organizations exist; a downgrade would merge their records. Remove them first."
        )
    op.drop_constraint("uq_videos_organization_sha256", "videos", type_="unique")
    op.create_unique_constraint("uq_videos_sha256", "videos", ["sha256"])
    op.drop_constraint("fk_videos_match_id_matches", "videos", type_="foreignkey")
    op.create_foreign_key("fk_videos_match_id_matches", "videos", "matches", ["match_id"], ["id"])
    for column in ("home_team_id", "away_team_id"):
        op.drop_constraint(f"fk_matches_{column}_teams", "matches", type_="foreignkey")
        op.create_foreign_key(f"fk_matches_{column}_teams", "matches", "teams", [column], ["id"])
    op.drop_constraint("uq_matches_identity", "matches", type_="unique")
    op.drop_constraint("uq_teams_identity", "teams", type_="unique")
    op.drop_constraint("uq_teams_organization_name", "teams", type_="unique")
    op.create_unique_constraint("uq_teams_name", "teams", ["name"])
    for table in reversed(OWNED):
        op.drop_index(f"ix_{table}_organization_id", table_name=table)
        op.drop_constraint(f"fk_{table}_organization_id_organizations", table, type_="foreignkey")
        op.drop_column(table, "organization_id")
    op.drop_table("organizations")
