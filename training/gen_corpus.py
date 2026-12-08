"""Builds the training text: 10 Oracle incident scenarios, each written up as
several incident reports with different databases, hosts, sizes and wording.
Teaching data only - simplified, not a runbook."""
import random, json
R = random.Random(19)

DBS = ["PRODFIN", "ERPDB", "MESPROD", "HRPRD", "SALESDB", "INVPROD", "CRMPRD", "BILLDB", "DWHPROD", "LOGIDB", "PAYPRD", "QASDB"]
HOSTS = ["blr-ora-01", "blr-ora-02", "racnode1", "racnode2", "dbhost07", "dbhost12", "exa-db03", "ora-prd-04"]
VERS = ["19.21", "19.24", "19.26", "23.26.1"]
TBS = ["USERS", "APP_DATA", "SALES_DATA", "INV_IDX", "FIN_DATA", "HR_DATA"]
SCHEMAS = ["APPUSER", "SALES", "FIN", "HRMS", "INV"]
TABLES = ["ORDERS", "INVOICES", "STOCK_MOVES", "PAYSLIPS", "AUDIT_LOG", "SHIPMENTS"]
DGS = ["DATA", "RECO", "DATA01", "FRA"]
def pick(x): return R.choice(x)

def s1():
    tbs, sch, tab = pick(TBS), pick(SCHEMAS), pick(TABLES); pct = pick([97, 98, 99, 100]); sz = pick([5, 10, 20, 30])
    return dict(title="Tablespace full", code="ORA-01653",
      symptom=pick([f"Application inserts into {sch}.{tab} are failing. Users report that saving a record returns an error.",
                    f"The batch job loading {sch}.{tab} stopped. New rows cannot be inserted."]),
      log=f"ORA-01653: unable to extend table {sch}.{tab} by 8192 in tablespace {tbs}",
      diag=[f"Check how full the tablespace is:\nSQL> select tablespace_name, used_percent from dba_tablespace_usage_metrics where tablespace_name = '{tbs}';\nThe tablespace {tbs} is {pct} percent used.",
            f"Check the datafiles and autoextend:\nSQL> select file_name, bytes/1024/1024 mb, autoextensible from dba_data_files where tablespace_name = '{tbs}';"],
      cause=pick([f"The tablespace {tbs} has no free space and the datafiles cannot autoextend. The table needs a new extent and Oracle cannot allocate it.",
                  f"Data growth filled tablespace {tbs}. The datafiles reached their maximum size, so the segment cannot extend."]),
      fix=f"Add a datafile to the tablespace:\nSQL> alter tablespace {tbs} add datafile '+DATA' size {sz}g autoextend on next 1g maxsize 32767m;\nThen ask the application team to retry the insert.",
      prev=f"Monitor used_percent and raise an alert at 85 percent. Review the growth trend of {tbs} every month.")

def s2():
    ret = pick([900, 1800, 3600]); q = pick([5400, 7200, 10800, 14400]); tab = pick(TABLES)
    return dict(title="Snapshot too old", code="ORA-01555",
      symptom=pick([f"A long running report on {tab} fails after {q//60} minutes.",
                    f"The nightly export fails after running for {q//60} minutes. Short queries work fine."]),
      log='ORA-01555: snapshot too old: rollback segment number 12 with name "_SYSSMU12_3456$" too small',
      diag=[f"Check undo retention:\nSQL> show parameter undo_retention\nundo_retention is {ret} seconds.",
            f"Check the longest query and the tuned retention:\nSQL> select max(maxquerylen), max(tuned_undoretention) from v$undostat;\nThe longest query ran {q} seconds, which is longer than the undo retention."],
      cause=pick(["The query needs a read consistent image of blocks that were changed after the query started. The undo for those changes was already overwritten, so Oracle cannot rebuild the old image.",
                  "Undo data needed for read consistency was overwritten before the long query finished. The undo tablespace is too small to keep undo for the full query time."]),
      fix=f"Increase undo retention and make sure the undo tablespace can hold it:\nSQL> alter system set undo_retention = {q + 1800} scope=both;\nSQL> alter tablespace UNDOTBS1 add datafile '+DATA' size 10g;\nAlso tune the query so that it runs faster, and avoid heavy DML on {tab} during the report.",
      prev="Size the undo tablespace for the longest query. Schedule long reports outside the batch update window.")

def s3():
    fra = pick([100, 200, 300, 500]); new = fra * 2
    return dict(title="Archiver stuck, recovery area full", code="ORA-00257",
      symptom=pick(["All application sessions hang. New connections fail with an archiver error. Only SYSDBA can connect.",
                    "The database is frozen. DML sessions wait on log file switch (archiving needed)."]),
      log=f"ORA-00257: Archiver error. Connect AS SYSDBA only until resolved.\nORA-19809: limit exceeded for recovery files\nORA-19815: WARNING: db_recovery_file_dest_size of {fra}G is 100.00% used",
      diag=["Check the fast recovery area usage:\nSQL> select file_type, percent_space_used, percent_space_reclaimable from v$recovery_area_usage;\nARCHIVED LOG is using almost all the space and nothing is reclaimable.",
            "Check the size limit:\nSQL> show parameter db_recovery_file_dest_size"],
      cause=pick(["The fast recovery area is full of archived logs. The archiver cannot write a new archived log, so the online redo logs cannot be reused and the database stops all changes.",
                  "The archive log backup job failed for two days. Archived logs were not deleted, the recovery area filled up, and the archiver process is stuck."]),
      fix=f"Free space by backing up and deleting archived logs:\nRMAN> backup archivelog all delete input;\nIf you need space immediately, increase the limit:\nSQL> alter system set db_recovery_file_dest_size = {new}g scope=both;\nThe archiver resumes automatically and sessions continue.",
      prev="Monitor v$recovery_area_usage and alert at 80 percent. Make sure the archive log backup job runs and reports failures.")

def s4():
    sch = pick(SCHEMAS); sz = pick([10, 20, 30])
    return dict(title="Temp tablespace full", code="ORA-01652",
      symptom=pick([f"A report from schema {sch} fails during a large sort. Other sessions also start failing.",
                    f"Queries with hash joins and order by fail for user {sch}."]),
      log="ORA-01652: unable to extend temp segment by 128 in tablespace TEMP",
      diag=["Check temp space:\nSQL> select tablespace_name, tablespace_size/1024/1024 mb, free_space/1024/1024 free_mb from dba_temp_free_space;",
            "Find which session is using temp:\nSQL> select s.sid, s.username, u.segtype, u.blocks from v$tempseg_usage u, v$session s where u.session_addr = s.saddr order by u.blocks desc;\nOne session is using most of the temp space for a hash join."],
      cause=pick(["One SQL statement is sorting or hash joining far more rows than expected and consumed all temp space. A missing join condition or a bad execution plan is the usual reason.",
                  "The temp tablespace is too small for the workload. Several parallel queries were sorting at the same time."]),
      fix=f"Add a tempfile for immediate relief:\nSQL> alter tablespace TEMP add tempfile '+DATA' size {sz}g;\nThen tune the SQL statement that uses the most temp space. Check the join conditions and the execution plan.",
      prev="Monitor temp usage. Review SQL that uses large sorts. Consider a separate temp tablespace for batch users.")

def s5():
    b = pick([4096, 4160, 32, 65560])
    return dict(title="Shared pool memory exhausted", code="ORA-04031",
      symptom=pick(["Sessions fail at random with a shared memory error. New logons are sometimes rejected.",
                    "The application throws memory allocation errors during peak hours. Parsing is slow."]),
      log=f'ORA-04031: unable to allocate {b} bytes of shared memory ("shared pool","unknown object","sga heap(1,0)","free memory")',
      diag=["Check free memory in the shared pool:\nSQL> select pool, name, bytes/1024/1024 mb from v$sgastat where pool = 'shared pool' and name = 'free memory';",
            "Check for SQL that does not use bind variables:\nSQL> select force_matching_signature, count(*) from v$sql group by force_matching_signature having count(*) > 100 order by 2 desc;\nThousands of similar statements differ only in literal values."],
      cause=pick(["The application builds SQL with literal values instead of bind variables. Every statement is hard parsed and stored separately, which fills and fragments the shared pool.",
                  "The shared pool is too small and fragmented. Oracle could not find a contiguous chunk of free memory for the request."]),
      fix="For immediate relief flush the shared pool, knowing that this causes hard parsing for a while:\nSQL> alter system flush shared_pool;\nThen increase the memory:\nSQL> alter system set sga_target = 24g scope=spfile;\nThe permanent fix is to change the application to use bind variables.",
      prev="Track hard parse rate in AWR. Work with developers so that SQL uses bind variables.")

def s6():
    tab = pick(TABLES); sid = pick([214, 388, 512, 733]); ser = pick([10231, 45120, 5521]); w = pick([600, 1800, 2400])
    return dict(title="Blocking session, row lock contention", code="enq: TX - row lock contention",
      symptom=pick([f"Users say the screen hangs when they update {tab}. No error is shown, the session just waits.",
                    f"Updates on {tab} are stuck. Active sessions keep increasing."]),
      log="No ORA error in the alert log. Sessions are waiting on event enq: TX - row lock contention.",
      diag=[f"Find the blocker:\nSQL> select sid, serial#, blocking_session, event, seconds_in_wait from v$session where blocking_session is not null;\nSeveral sessions are blocked by session {sid} for {w} seconds.",
            f"Check what the blocker is doing:\nSQL> select sid, serial#, status, sql_id, last_call_et from v$session where sid = {sid};\nThe blocking session is INACTIVE. It updated rows and never committed."],
      cause=pick(["A session updated rows and did not commit or roll back. Other sessions that want the same rows must wait until the lock is released.",
                  "A user ran an update from a SQL tool and left the transaction open. The row locks are held until commit."]),
      fix=f"Ask the owner of the blocking session to commit or roll back. If the owner cannot be reached, kill the blocker:\nSQL> alter system kill session '{sid},{ser}' immediate;\nThe waiting sessions continue as soon as the lock is released.",
      prev="Keep transactions short. Applications must commit promptly. Set an idle timeout for sessions that hold locks.")

def s7():
    t1, t2 = R.sample(TABLES, 2)
    return dict(title="Deadlock", code="ORA-00060",
      symptom=pick([f"A batch program fails from time to time with a deadlock error on {t1}.",
                    "Two application jobs fail when they run at the same time. Each one works when it runs alone."]),
      log="ORA-00060: deadlock detected while waiting for resource\nThe alert log points to a trace file that contains the deadlock graph.",
      diag=["Open the trace file named in the alert log and read the deadlock graph. It shows two sessions, each holding a TX lock in exclusive mode and waiting for the lock held by the other.",
            f"Check for foreign keys without an index:\nSQL> select table_name, constraint_name from dba_constraints where constraint_type = 'R' and owner = '{pick(SCHEMAS)}';"],
      cause=pick([f"Session one locked a row in {t1} and then wanted a row in {t2}. Session two locked the same rows in the opposite order. Each waits for the other, so Oracle detects the deadlock and rolls back one statement.",
                  "The application locks rows in a different order in two code paths. A deadlock is an application design problem, not a database bug."]),
      fix="Oracle already resolved the deadlock by rolling back one statement. The failed session must roll back and retry. The real fix is in the application: lock rows in the same order in every transaction, and create an index on unindexed foreign key columns.",
      prev="Review the deadlock graph with the developers. Keep transactions short and lock rows in a consistent order.")

def s8():
    n = pick(["racnode1", "racnode2"]); o = "racnode2" if n == "racnode1" else "racnode1"
    return dict(title="RAC node eviction", code="CRS-1607",
      symptom=pick([f"Node {n} rebooted without warning. Instances on {n} went down and sessions failed over to {o}.",
                    f"The cluster evicted node {n}. Services relocated to {o}."]),
      log=f"CRS-1612: Network communication with node {n} (2) has been missing for 50% of the timeout interval.\nCRS-1610: Network communication with node {n} (2) has been missing for 90% of the timeout interval.\nCRS-1607: Node {n} is being evicted in cluster incarnation 412345678",
      diag=["Read the ocssd trace on both nodes and compare the timestamps of the missed network heartbeats.\nCheck the CSS timeout:\n$ crsctl get css misscount\nThe misscount is 30 seconds.",
            "Check the private interconnect:\n$ oifcfg getif\n$ ping -I eth1 -c 5 racnode2-priv\nCheck /var/log/messages for link down messages on the private interface. Check OSWatcher data for CPU and memory starvation at the time of the eviction."],
      cause=pick([f"The private interconnect between the nodes failed. Node {n} missed the network heartbeat for longer than misscount, so CSS evicted it to protect the cluster from split brain.",
                  f"Node {n} was starved of CPU and memory, so the ocssd process could not send the network heartbeat in time. After 30 seconds the other node evicted it."]),
      fix=f"Repair the private network: check the NIC, the cable, the switch port and the bonding configuration. After the network is stable, start the clusterware on the evicted node:\n# crsctl start crs\nThen verify:\n$ crsctl check cluster -all\n$ crsctl stat res -t",
      prev="Use redundant private interfaces. Monitor packet loss on the interconnect. Keep OSWatcher running so that evidence is available.")

def s9():
    dg = pick(DGS); free = pick([120, 512, 980]); d = pick(["05", "06", "07", "08"])
    return dict(title="ASM diskgroup full", code="ORA-15041",
      symptom=pick([f"Adding a datafile fails. Datafiles in diskgroup {dg} cannot autoextend.",
                    f"Backups and datafile extensions fail because diskgroup {dg} has no space."]),
      log=f'ORA-15041: diskgroup "{dg}" space exhausted',
      diag=[f"Check diskgroup space:\nSQL> select name, type, total_mb, free_mb, usable_file_mb from v$asm_diskgroup;\nDiskgroup {dg} has {free} MB free and usable_file_mb is close to zero.",
            "The same check from the command line:\n$ asmcmd lsdg"],
      cause=pick([f"Diskgroup {dg} is full. With normal redundancy every extent is mirrored, so usable_file_mb is the number that matters, not free_mb.",
                  f"Database growth consumed diskgroup {dg}. No new extents can be allocated for any file in the diskgroup."]),
      fix=f"Add a disk to the diskgroup and let ASM rebalance:\nSQL> alter diskgroup {dg} add disk '/dev/mapper/asm_{dg.lower()}{d}' rebalance power 8;\nMonitor the rebalance:\nSQL> select operation, state, power, est_minutes from v$asm_operation;\nSpace becomes available while the rebalance runs.",
      prev="Alert on usable_file_mb, not only on free_mb. Plan capacity before the diskgroup passes 80 percent.")

def s10():
    lag = pick([45, 90, 180, 360]); seq = pick([88211, 90455, 120377])
    return dict(title="Data Guard standby lag", code="ORA-16853",
      symptom=pick([f"The standby database is {lag} minutes behind the primary. The broker shows a warning.",
                    f"Monitoring reports that the standby apply lag is {lag} minutes and growing."]),
      log="ORA-16853: apply lag has exceeded specified threshold",
      diag=["Check the lag on the standby:\nSQL> select name, value, time_computed from v$dataguard_stats where name in ('transport lag', 'apply lag');",
            f"Check the broker and the gap:\nDGMGRL> show configuration;\nSQL> select thread#, low_sequence#, high_sequence# from v$archive_gap;\nThere is a gap starting at sequence {seq}.\nSQL> select process, status, sequence# from v$managed_standby;\nThe MRP process is waiting for the missing log."],
      cause=pick(["A network problem stopped redo transport for a while. The standby is missing archived logs, so the apply process waits for the gap to be resolved.",
                  "The managed recovery process stopped after an error and was not restarted. Redo is arriving but nobody applies it, so the apply lag grows."]),
      fix="Fix redo transport first and check log_archive_dest_2 on the primary. If recovery is stopped, start it on the standby:\nSQL> alter database recover managed standby database disconnect from session;\nIf logs are missing, restore them on the primary so that they can be shipped, and the gap resolves automatically.",
      prev="Alert on transport lag and apply lag separately. Check the broker status every day.")

SCEN = [s1, s2, s3, s4, s5, s6, s7, s8, s9, s10]

def render(f):
    d = f(); db, host, ver = pick(DBS), pick(HOSTS), pick(VERS)
    diag = "\n".join(f"{i+1}. {x}" for i, x in enumerate(d["diag"]))
    return (f"INCIDENT: {d['title']}\nERROR: {d['code']}\nDATABASE: {db} version {ver} on host {host}\n"
            f"SYMPTOM: {d['symptom']}\nALERT LOG:\n{d['log']}\nDIAGNOSIS:\n{diag}\n"
            f"ROOT CAUSE: {d['cause']}\nFIX: {d['fix']}\nPREVENTION: {d['prev']}\n")

if __name__ == "__main__":
    N = 14
    docs = [render(f) for f in SCEN for _ in range(N)]
    R.shuffle(docs)
    open("corpus.txt", "w").write("\n".join(docs))
    words = sum(len(x.split()) for x in docs)
    one = [render(f) for f in SCEN]
    json.dump({"docs": len(docs), "words": words, "chars": sum(map(len, docs)), "pages": round(words / 500),
               "titles": [[x.split("\n")[0][10:], x.split("\n")[1][7:]] for x in one], "example": one[1]},
              open("corpus_meta.json", "w"))
    print(len(docs), words, round(words / 500))
