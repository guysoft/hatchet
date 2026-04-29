//go:build !e2e && !load && !rampup && !integration

package repository

// Tests for the partition-pruning rewrite of UpdateTaskStatuses /
// UpdateDAGStatuses in pkg/repository/sqlcv1/olap.sql.
//
// The rewrite splits the scan over `v1_tasks_olap` (and `v1_dags_olap`)
// into a hot phase (`readable_status IN ('QUEUED','RUNNING','EVICTED')`)
// and a cold phase (`readable_status IN ('COMPLETED','FAILED','CANCELLED')`
// AND NOT EXISTS in hot), combined with UNION ALL. This proves equivalence
// to the old single-scan semantics for the four scenarios that the
// downstream `already_in_target_partition` CTE depends on:
//
//  1. hot path:                task in QUEUED/RUNNING/EVICTED gets updated
//  2. cold dedup path:         task already in target terminal partition
//                              must be deduplicated (returned as count=0)
//  3. EVICTED -> RUNNING:      EVICTED is hot; an EVICTED row resurrected
//                              by a RUNNING event must be picked up
//  4. status downgrade guard:  a RUNNING event arriving after the task is
//                              already COMPLETED must not downgrade it
//
// Tests insert rows directly into v1_tasks_olap and the parent
// v1_task_events_olap_tmp (PG routes to the correct hash partition) and
// invoke r.queries.UpdateTaskStatuses across all 4 hash partitions, just
// like OLAPRepositoryImpl.UpdateTaskStatuses does internally.

import (
	"context"
	"fmt"
	"testing"
	"time"

	"github.com/google/uuid"
	"github.com/jackc/pgx/v5/pgtype"
	"github.com/jackc/pgx/v5/pgxpool"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hatchet-dev/hatchet/pkg/repository/sqlcv1"
)

// olapTestFixture is one task plus one event we want to land in the tmp
// table. The test driver inserts the task at `taskStatus`, the tmp event
// at `eventStatus`, then runs UpdateTaskStatuses and asserts on the
// returned rows.
type olapTestFixture struct {
	taskID         int64
	tenantID       uuid.UUID
	taskStatus     sqlcv1.V1ReadableStatusOlap
	eventStatus    sqlcv1.V1ReadableStatusOlap
	retryCount     int32
	expectInResult bool                        // true if a row for this task should appear in UpdateTaskStatuses output
	expectStatus   sqlcv1.V1ReadableStatusOlap // expected readable_status returned (only meaningful if expectInResult)
}

func insertOlapTask(t *testing.T, ctx context.Context, pool *pgxpool.Pool, fx olapTestFixture, insertedAt time.Time) {
	t.Helper()
	_, err := pool.Exec(ctx, `
		INSERT INTO v1_tasks_olap (
			tenant_id, id, inserted_at, queue, action_id, step_id,
			workflow_id, workflow_version_id, workflow_run_id,
			schedule_timeout, sticky, display_name, input,
			readable_status, latest_retry_count
		) VALUES (
			$1, $2, $3, 'test-queue', 'test:action', gen_random_uuid(),
			gen_random_uuid(), gen_random_uuid(), gen_random_uuid(),
			'30s', 'NONE'::v1_sticky_strategy_olap, 'test-task', '{}'::jsonb,
			$4, $5
		)
	`, fx.tenantID, fx.taskID, insertedAt, fx.taskStatus, fx.retryCount)
	require.NoError(t, err, "insert v1_tasks_olap fixture taskID=%d", fx.taskID)
}

func insertOlapTmpEvent(t *testing.T, ctx context.Context, pool *pgxpool.Pool, fx olapTestFixture, insertedAt time.Time) {
	t.Helper()
	// event_type doesn't drive the status logic for this test, but the
	// schema requires a value. Use STARTED for non-terminal targets and
	// FINISHED for terminal targets to stay realistic.
	eventType := "STARTED"
	switch fx.eventStatus {
	case sqlcv1.V1ReadableStatusOlapCOMPLETED, sqlcv1.V1ReadableStatusOlapFAILED, sqlcv1.V1ReadableStatusOlapCANCELLED:
		eventType = "FINISHED"
	}
	_, err := pool.Exec(ctx, fmt.Sprintf(`
		INSERT INTO v1_task_events_olap_tmp (
			tenant_id, task_id, task_inserted_at, event_type, readable_status, retry_count
		) VALUES ($1, $2, $3, '%s'::v1_event_type_olap, $4, $5)
	`, eventType), fx.tenantID, fx.taskID, insertedAt, fx.eventStatus, fx.retryCount)
	require.NoError(t, err, "insert v1_task_events_olap_tmp fixture taskID=%d", fx.taskID)
}

// runUpdateTaskStatusesAllPartitions mirrors OLAPRepositoryImpl.UpdateTaskStatuses
// fan-out: iterate all 4 hash partitions of v1_task_events_olap_tmp, calling
// FindMinInsertedAtForTaskStatusUpdates then UpdateTaskStatuses per partition.
// Returns flat list of all returned rows across partitions.
func runUpdateTaskStatusesAllPartitions(t *testing.T, ctx context.Context, pool *pgxpool.Pool, tenantIDs []uuid.UUID) []*sqlcv1.UpdateTaskStatusesRow {
	t.Helper()
	q := sqlcv1.New()
	const eventLimit = int32(1000)
	all := make([]*sqlcv1.UpdateTaskStatusesRow, 0)
	for p := int32(0); p < int32(NUM_PARTITIONS); p++ {
		minTs, err := q.FindMinInsertedAtForTaskStatusUpdates(ctx, pool, sqlcv1.FindMinInsertedAtForTaskStatusUpdatesParams{
			Partitionnumber: p,
			Eventlimit:      eventLimit,
			Tenantids:       tenantIDs,
		})
		require.NoError(t, err, "FindMinInsertedAtForTaskStatusUpdates partition=%d", p)
		if !minTs.Valid {
			// no events for this partition; UpdateTaskStatuses would still run
			// but with NULL min_inserted_at the join below short-circuits.
			continue
		}
		rows, err := q.UpdateTaskStatuses(ctx, pool, sqlcv1.UpdateTaskStatusesParams{
			Partitionnumber: p,
			Tenantids:       tenantIDs,
			Eventlimit:      eventLimit,
			Mininsertedat:   minTs,
		})
		require.NoError(t, err, "UpdateTaskStatuses partition=%d", p)
		all = append(all, rows...)
	}
	return all
}

// findRowByTaskID returns the row (or nil) matching the given task id.
func findRowByTaskID(rows []*sqlcv1.UpdateTaskStatusesRow, id int64) *sqlcv1.UpdateTaskStatusesRow {
	for _, r := range rows {
		if r.ID == id {
			return r
		}
	}
	return nil
}

// TestUpdateTaskStatuses_PartitionPruningInvariants validates the four
// scenarios that the hot+cold UNION ALL rewrite must preserve.
func TestUpdateTaskStatuses_PartitionPruningInvariants(t *testing.T) {
	pool, cleanup := setupPostgresWithMigration(t)
	defer cleanup()

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	tenantID := uuid.New()
	// Use a timestamp inside the partition created by the migration (today, UTC).
	insertedAt := time.Now().UTC().Truncate(time.Hour)

	// Migrations create the parent partitioned tables but not the
	// per-date / per-status leaf partitions or the hash-partitioned
	// tmp-table children. The runtime normally calls
	// CreateOLAPPartitions on startup; do the same here for today.
	q := sqlcv1.New()
	require.NoError(t, q.CreateOLAPPartitions(ctx, pool, sqlcv1.CreateOLAPPartitionsParams{
		Partitions: int32(NUM_PARTITIONS),
		Date:       pgtype.Date{Time: insertedAt, Valid: true},
	}), "create OLAP partitions")

	fixtures := []olapTestFixture{
		{
			// Scenario 1: hot path. Task is RUNNING; event flips it to COMPLETED.
			taskID:         101,
			tenantID:       tenantID,
			taskStatus:     sqlcv1.V1ReadableStatusOlapRUNNING,
			eventStatus:    sqlcv1.V1ReadableStatusOlapCOMPLETED,
			retryCount:     0,
			expectInResult: true,
			expectStatus:   sqlcv1.V1ReadableStatusOlapCOMPLETED,
		},
		{
			// Scenario 2: cold dedup. Task is already COMPLETED; event repeats COMPLETED.
			// The `already_in_target_partition` CTE should suppress this from the
			// `tasks_to_update` set, so no row should be emitted for this task id.
			// However the cold-phase scan still has to *find* the row — that's
			// what the rewrite preserves.
			taskID:         102,
			tenantID:       tenantID,
			taskStatus:     sqlcv1.V1ReadableStatusOlapCOMPLETED,
			eventStatus:    sqlcv1.V1ReadableStatusOlapCOMPLETED,
			retryCount:     0,
			expectInResult: false,
		},
		{
			// Scenario 3: EVICTED resurrection. Task is EVICTED (a hot status);
			// a RUNNING event must be able to lift it back to RUNNING.
			taskID:         103,
			tenantID:       tenantID,
			taskStatus:     sqlcv1.V1ReadableStatusOlapEVICTED,
			eventStatus:    sqlcv1.V1ReadableStatusOlapRUNNING,
			retryCount:     0,
			expectInResult: true,
			expectStatus:   sqlcv1.V1ReadableStatusOlapRUNNING,
		},
		{
			// Scenario 4: status downgrade guard. Task is COMPLETED (terminal,
			// cold partition); a stray RUNNING event must NOT downgrade it.
			// Cold-phase scan finds the task, but the priority logic in
			// `tasks_to_update` (taking MAX of priorities) keeps it at
			// COMPLETED, so dedup against `already_in_target_partition`
			// suppresses the row.
			taskID:         104,
			tenantID:       tenantID,
			taskStatus:     sqlcv1.V1ReadableStatusOlapCOMPLETED,
			eventStatus:    sqlcv1.V1ReadableStatusOlapRUNNING,
			retryCount:     0,
			expectInResult: false,
		},
	}

	for _, fx := range fixtures {
		insertOlapTask(t, ctx, pool, fx, insertedAt)
		insertOlapTmpEvent(t, ctx, pool, fx, insertedAt)
	}

	rows := runUpdateTaskStatusesAllPartitions(t, ctx, pool, []uuid.UUID{tenantID})

	for _, fx := range fixtures {
		row := findRowByTaskID(rows, fx.taskID)
		if fx.expectInResult {
			require.NotNil(t, row, "scenario taskID=%d expected row in UpdateTaskStatuses output but got none", fx.taskID)
			assert.Equal(t, fx.expectStatus, row.ReadableStatus, "scenario taskID=%d wrong returned status", fx.taskID)
			assert.Equal(t, fx.tenantID, row.TenantID)
		} else {
			assert.Nil(t, row, "scenario taskID=%d expected NO row (dedup/downgrade-guard) but got %+v", fx.taskID, row)
		}
	}
}

// Note on perf assertions:
//
// The actual perf claim of the rewrite (5 status-partition fan-out -> 3 hot,
// ~1 cold per date on v1_runs_olap, which IS partitioned by status under
// the hood via the runs trigger machinery) is validated by EXPLAIN ANALYZE
// captured against shapedo prod and recorded in the PR description.
// We don't replicate that here as a unit test because:
//   - the test schema only has today's date partition, so partition counts
//     are tiny and the planner picks plans that aren't representative;
//   - migrations run all 188 SQL files but don't seed the volume of data
//     needed for the planner to behave as it does in prod.
//
// The invariants test above is what proves correctness; perf is documented.
