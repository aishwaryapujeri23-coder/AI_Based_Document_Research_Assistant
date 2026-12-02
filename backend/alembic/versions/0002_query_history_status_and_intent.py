"""query history status and intent

Revision ID: 0002
Revises: 0001
"""
from alembic import op
import sqlalchemy as sa


revision = '0002'
down_revision = '0001'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('query_history', sa.Column('intent', sa.String(length=32), nullable=True))
    op.add_column('query_history', sa.Column('status', sa.String(length=32), nullable=True))
    op.create_index(op.f('ix_query_history_status'), 'query_history', ['status'], unique=False)


def downgrade() -> None:
    op.drop_index(op.f('ix_query_history_status'), table_name='query_history')
    op.drop_column('query_history', 'status')
    op.drop_column('query_history', 'intent')
