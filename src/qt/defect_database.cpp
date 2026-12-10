#include "defect_database.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QSqlError>
#include <QSqlQuery>
#include <QTextStream>
#include <QVariant>

#include <atomic>

namespace {

std::atomic<int> gConnSeq{1};

QString csvEscape(const QString& s)
{
    if (s.contains(QLatin1Char(',')) || s.contains(QLatin1Char('"')) || s.contains(QLatin1Char('\n'))) {
        QString out = s;
        out.replace(QLatin1Char('"'), QStringLiteral("\"\""));
        return QLatin1Char('"') + out + QLatin1Char('"');
    }
    return s;
}

} // namespace

DefectDatabase::~DefectDatabase()
{
    close();
}

bool DefectDatabase::open(const QString& dbPath, QString* errOut)
{
    close();

    QFileInfo fi(dbPath);
    if (!fi.absoluteDir().exists()) {
        fi.absoluteDir().mkpath(QStringLiteral("."));
    }

    connName_ = QStringLiteral("defect_db_%1").arg(gConnSeq.fetch_add(1));
    db_ = QSqlDatabase::addDatabase(QStringLiteral("QSQLITE"), connName_);
    db_.setDatabaseName(fi.absoluteFilePath());

    if (!db_.open()) {
        if (errOut) *errOut = db_.lastError().text();
        close();
        return false;
    }

    QSqlQuery q(db_);
    // 启用外键约束 + WAL 模式提升并发读写性能
    q.exec(QStringLiteral("PRAGMA foreign_keys = ON;"));
    q.exec(QStringLiteral("PRAGMA journal_mode = WAL;"));

    const QString createInspections = QStringLiteral(
        "CREATE TABLE IF NOT EXISTS inspections ("
        "  id            INTEGER PRIMARY KEY AUTOINCREMENT,"
        "  timestamp     TEXT    NOT NULL,"
        "  source        TEXT    NOT NULL,"
        "  status        TEXT    NOT NULL,"
        "  defect_count  INTEGER NOT NULL DEFAULT 0,"
        "  summary       TEXT    DEFAULT '',"
        "  preprocess_ms REAL    NOT NULL DEFAULT 0,"
        "  infer_ms      REAL    NOT NULL DEFAULT 0,"
        "  total_ms      REAL    NOT NULL DEFAULT 0,"
        "  rect_long_px  REAL    NOT NULL DEFAULT 0,"
        "  rect_short_px REAL    NOT NULL DEFAULT 0,"
        "  model_name    TEXT    DEFAULT '',"
        "  snapshot_path TEXT    DEFAULT ''"
        ");");

    if (!q.exec(createInspections)) {
        if (errOut) *errOut = q.lastError().text();
        close();
        return false;
    }

    const QString createDefects = QStringLiteral(
        "CREATE TABLE IF NOT EXISTS defects ("
        "  id            INTEGER PRIMARY KEY AUTOINCREMENT,"
        "  inspection_id INTEGER NOT NULL,"
        "  class_id      INTEGER NOT NULL,"
        "  class_name    TEXT    NOT NULL,"
        "  confidence    REAL    NOT NULL,"
        "  x             INTEGER NOT NULL,"
        "  y             INTEGER NOT NULL,"
        "  w             INTEGER NOT NULL,"
        "  h             INTEGER NOT NULL,"
        "  FOREIGN KEY(inspection_id) REFERENCES inspections(id) ON DELETE CASCADE"
        ");");

    if (!q.exec(createDefects)) {
        if (errOut) *errOut = q.lastError().text();
        close();
        return false;
    }

    q.exec(QStringLiteral("CREATE INDEX IF NOT EXISTS idx_inspections_ts ON inspections(timestamp DESC);"));
    q.exec(QStringLiteral("CREATE INDEX IF NOT EXISTS idx_inspections_status ON inspections(status);"));
    q.exec(QStringLiteral("CREATE INDEX IF NOT EXISTS idx_defects_insp_id ON defects(inspection_id);"));

    dbPath_ = fi.absoluteFilePath();
    return true;
}

void DefectDatabase::close()
{
    if (db_.isValid()) {
        if (db_.isOpen())
            db_.close();
        db_ = QSqlDatabase();
    }
    if (!connName_.isEmpty()) {
        QSqlDatabase::removeDatabase(connName_);
        connName_.clear();
    }
    dbPath_.clear();
}

bool DefectDatabase::isOpen() const
{
    return db_.isValid() && db_.isOpen();
}

qint64 DefectDatabase::insertInspection(const InspectionRecord& rec,
                                        const std::vector<vision::Detection>& detections,
                                        QString* errOut)
{
    if (!isOpen()) {
        if (errOut) *errOut = QStringLiteral("数据库未打开");
        return -1;
    }

    if (!db_.transaction()) {
        if (errOut) *errOut = db_.lastError().text();
        return -1;
    }

    QSqlQuery q(db_);
    q.prepare(QStringLiteral(
        "INSERT INTO inspections "
        "(timestamp, source, status, defect_count, summary, preprocess_ms, infer_ms, total_ms, "
        " rect_long_px, rect_short_px, model_name, snapshot_path) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);"));
    q.addBindValue(rec.timestamp);
    q.addBindValue(rec.source);
    q.addBindValue(rec.status);
    q.addBindValue(rec.defectCount);
    q.addBindValue(rec.summary);
    q.addBindValue(rec.preprocessMs);
    q.addBindValue(rec.inferMs);
    q.addBindValue(rec.totalMs);
    q.addBindValue(rec.rectLongPx);
    q.addBindValue(rec.rectShortPx);
    q.addBindValue(rec.modelName);
    q.addBindValue(rec.snapshotPath);

    if (!q.exec()) {
        if (errOut) *errOut = q.lastError().text();
        db_.rollback();
        return -1;
    }

    const qint64 inspId = q.lastInsertId().toLongLong();

    if (!detections.empty()) {
        QSqlQuery dq(db_);
        dq.prepare(QStringLiteral(
            "INSERT INTO defects "
            "(inspection_id, class_id, class_name, confidence, x, y, w, h) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?);"));

        for (const auto& d : detections) {
            dq.addBindValue(inspId);
            dq.addBindValue(d.classId);
            dq.addBindValue(QString::fromStdString(d.className));
            dq.addBindValue(static_cast<double>(d.confidence));
            dq.addBindValue(d.box.x);
            dq.addBindValue(d.box.y);
            dq.addBindValue(d.box.width);
            dq.addBindValue(d.box.height);
            if (!dq.exec()) {
                if (errOut) *errOut = dq.lastError().text();
                db_.rollback();
                return -1;
            }
        }
    }

    if (!db_.commit()) {
        if (errOut) *errOut = db_.lastError().text();
        db_.rollback();
        return -1;
    }

    return inspId;
}

QVector<InspectionRecord> DefectDatabase::queryRecent(int limit, const QString& statusFilter) const
{
    QVector<InspectionRecord> out;
    if (!isOpen()) return out;

    QSqlQuery q(db_);
    if (statusFilter.isEmpty()) {
        q.prepare(QStringLiteral(
            "SELECT id, timestamp, source, status, defect_count, summary, "
            "       preprocess_ms, infer_ms, total_ms, rect_long_px, rect_short_px, "
            "       model_name, snapshot_path "
            "FROM inspections ORDER BY id DESC LIMIT ?;"));
        q.addBindValue(limit);
    } else {
        q.prepare(QStringLiteral(
            "SELECT id, timestamp, source, status, defect_count, summary, "
            "       preprocess_ms, infer_ms, total_ms, rect_long_px, rect_short_px, "
            "       model_name, snapshot_path "
            "FROM inspections WHERE status = ? ORDER BY id DESC LIMIT ?;"));
        q.addBindValue(statusFilter);
        q.addBindValue(limit);
    }

    if (!q.exec()) return out;

    while (q.next()) {
        InspectionRecord r;
        r.id           = q.value(0).toLongLong();
        r.timestamp    = q.value(1).toString();
        r.source       = q.value(2).toString();
        r.status       = q.value(3).toString();
        r.defectCount  = q.value(4).toInt();
        r.summary      = q.value(5).toString();
        r.preprocessMs = q.value(6).toDouble();
        r.inferMs      = q.value(7).toDouble();
        r.totalMs      = q.value(8).toDouble();
        r.rectLongPx   = q.value(9).toDouble();
        r.rectShortPx  = q.value(10).toDouble();
        r.modelName    = q.value(11).toString();
        r.snapshotPath = q.value(12).toString();
        out.push_back(std::move(r));
    }
    return out;
}

DatabaseStats DefectDatabase::queryStats() const
{
    DatabaseStats st;
    if (!isOpen()) return st;

    QSqlQuery q(db_);
    if (q.exec(QStringLiteral(
            "SELECT COUNT(*), "
            "       SUM(CASE WHEN status = 'OK' THEN 1 ELSE 0 END), "
            "       SUM(CASE WHEN status = 'NG' THEN 1 ELSE 0 END), "
            "       AVG(total_ms) "
            "FROM inspections;")) && q.next()) {
        st.totalCount = q.value(0).toInt();
        st.okCount    = q.value(1).toInt();
        st.ngCount    = q.value(2).toInt();
        st.avgTotalMs = q.value(3).toDouble();
        st.yieldRate  = st.totalCount > 0
                            ? (100.0 * static_cast<double>(st.okCount) / static_cast<double>(st.totalCount))
                            : 100.0;
    }
    return st;
}

bool DefectDatabase::exportCsv(const QString& csvPath, QString* errOut) const
{
    if (!isOpen()) {
        if (errOut) *errOut = QStringLiteral("数据库未打开");
        return false;
    }

    QFile file(csvPath);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) {
        if (errOut) *errOut = file.errorString();
        return false;
    }

    // 写入 UTF-8 BOM，确保 Windows Excel 直接打开中文不乱码
    file.write("\xEF\xBB\xBF");

    QTextStream ts(&file);
    ts << "ID,Timestamp,Source,Status,DefectCount,Summary,PreprocessMs,InferMs,TotalMs,RectLongPx,RectShortPx,Model,SnapshotPath\n";

    const QVector<InspectionRecord> rows = queryRecent(100000);
    for (const auto& r : rows) {
        ts << r.id << ','
           << csvEscape(r.timestamp) << ','
           << csvEscape(r.source) << ','
           << csvEscape(r.status) << ','
           << r.defectCount << ','
           << csvEscape(r.summary) << ','
           << QString::number(r.preprocessMs, 'f', 2) << ','
           << QString::number(r.inferMs, 'f', 2) << ','
           << QString::number(r.totalMs, 'f', 2) << ','
           << QString::number(r.rectLongPx, 'f', 2) << ','
           << QString::number(r.rectShortPx, 'f', 2) << ','
           << csvEscape(r.modelName) << ','
           << csvEscape(r.snapshotPath) << '\n';
    }
    return true;
}

bool DefectDatabase::clearAll(QString* errOut)
{
    if (!isOpen()) {
        if (errOut) *errOut = QStringLiteral("数据库未打开");
        return false;
    }
    QSqlQuery q(db_);
    if (!q.exec(QStringLiteral("DELETE FROM defects;")) ||
        !q.exec(QStringLiteral("DELETE FROM inspections;"))) {
        if (errOut) *errOut = q.lastError().text();
        return false;
    }
    return true;
}
