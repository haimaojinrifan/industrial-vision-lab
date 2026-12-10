// defect_database.h —— 基于 Qt6::Sql (SQLite) 的工业缺陷检测数据持久化模块
//
// 数据库表结构：
//   1. inspections: 每次检测的汇总记录（时间、来源、OK/NG、缺陷数、各阶段耗时、尺寸测量、模型名、NG 截图路径）
//   2. defects:     每次检测检出的明细目标（外键关联 inspections.id、类别、置信度、边框坐标）
#pragma once

#include "vision/yolo_detector.h"

#include <QSqlDatabase>
#include <QString>
#include <QVector>

#include <vector>

struct InspectionRecord
{
    qint64  id           = 0;
    QString timestamp;          // ISO-8601: yyyy-MM-dd HH:mm:ss.zzz
    QString source;             // "camera" 或 图片文件名
    QString status;             // "OK" 或 "NG"
    int     defectCount  = 0;
    QString summary;            // 简短摘要，例如 "scratch(0.87), dent(0.72)"
    double  preprocessMs = 0.0;
    double  inferMs      = 0.0;
    double  totalMs      = 0.0;
    double  rectLongPx   = 0.0;
    double  rectShortPx  = 0.0;
    QString modelName;
    QString snapshotPath;
};

struct DatabaseStats
{
    int    totalCount = 0;
    int    okCount    = 0;
    int    ngCount    = 0;
    double yieldRate  = 100.0;  // 良率 (%)
    double avgTotalMs = 0.0;
};

class DefectDatabase
{
public:
    DefectDatabase() = default;
    ~DefectDatabase();

    DefectDatabase(const DefectDatabase&) = delete;
    DefectDatabase& operator=(const DefectDatabase&) = delete;

    // 打开/创建 SQLite 数据库并初始化表结构与索引
    bool open(const QString& dbPath, QString* errOut = nullptr);
    void close();
    bool isOpen() const;
    QString dbPath() const { return dbPath_; }

    // 事务写入一次检测汇总 + 全部明细目标；返回新插入的 inspection id（失败返回 -1）
    qint64 insertInspection(const InspectionRecord& rec,
                            const std::vector<vision::Detection>& detections,
                            QString* errOut = nullptr);

    // 查询最近的检测记录（statusFilter: "" = 全部, "OK", "NG"）
    QVector<InspectionRecord> queryRecent(int limit = 200,
                                          const QString& statusFilter = QString()) const;

    // 统计看板汇总数据
    DatabaseStats queryStats() const;

    // 导出全部记录到 CSV 文件（UTF-8 with BOM，Excel 直接打开不乱码）
    bool exportCsv(const QString& csvPath, QString* errOut = nullptr) const;

    // 清空历史记录（用于测试或重置批次）
    bool clearAll(QString* errOut = nullptr);

private:
    QString      connName_;
    QString      dbPath_;
    QSqlDatabase db_;
};
