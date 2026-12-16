#pragma once

#include "defect_database.h"
#include "inspection_worker.h"
#include "vision/rect_measurer.h"

#include <QMainWindow>
#include <QPixmap>
#include <QSet>
#include <QString>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QPushButton;
class QResizeEvent;
class QTableWidget;
class QTextEdit;
class QThread;
class QTimer;

// 工业零件缺陷检测系统主窗口：
//   - 左侧：实时预览区（支持原图 / OpenCV 预处理图 / YOLO 检测结果视图切换）+ 顶部状态条
//   - 右侧：参数配置（ONNX 模型、OpenCV 预处理、置信度/NMS）+ 良率统计看板 + SQLite 缺陷记录表 + 日志
//   - 后台：独立 QThread 运行 InspectionWorker，保证 30fps 相机预览与 UI 交互零卡顿
class MainWindow : public QMainWindow
{
    Q_OBJECT

public:
    explicit MainWindow(QWidget *parent = nullptr);
    ~MainWindow() override;

    // 打开一张静态图（main 里可以用 argv[1] 传进来）
    bool loadImage(const QString &path);
    // 启用启动后自动执行一次检测并截取主窗口截图退出（用于生成文档预览图）
    void enableAutoSnapshotAndQuit(const QString &savePath);

protected:
    void resizeEvent(QResizeEvent *event) override;

private:
    struct Ui {
        // 左侧预览与视图切换
        QLabel *statusBanner      = nullptr;
        QComboBox *comboViewMode  = nullptr;
        QLabel *preview           = nullptr;

        // 统计看板
        QLabel *lblStatTotal      = nullptr;
        QLabel *lblStatOk         = nullptr;
        QLabel *lblStatNg         = nullptr;
        QLabel *lblStatYield      = nullptr;
        QLabel *lblStatLatency    = nullptr;

        // 模型与参数区
        QLabel *lblModelInfo      = nullptr;
        QPushButton *btnLoadModel = nullptr;
        QComboBox *comboDenoise   = nullptr;
        QCheckBox *chkClahe       = nullptr;
        QCheckBox *chkSharpen     = nullptr;
        QCheckBox *chkRectMeasure = nullptr;
        QCheckBox *chkAutoSaveDb  = nullptr;
        QCheckBox *chkSaveNgSnap  = nullptr;
        QDoubleSpinBox *spinConf  = nullptr;
        QDoubleSpinBox *spinNms   = nullptr;

        // 数据库历史表
        QComboBox *comboDbFilter  = nullptr;
        QPushButton *btnRefreshDb = nullptr;
        QPushButton *btnExportCsv = nullptr;
        QTableWidget *tableDb     = nullptr;

        // 日志
        QTextEdit *log            = nullptr;

        // 底部主操作栏
        QPushButton *btnOpenCamera = nullptr;
        QPushButton *btnOpenImage  = nullptr;
        QPushButton *btnDetectOnce = nullptr;
        QPushButton *btnRealtime   = nullptr;
        QPushButton *btnMeasure    = nullptr;
    };

    void buildUi();
    void buildConnections();
    void initWorkerThread();
    void initDatabase();
    void autoLoadDefaultModel();

    InspectionParams currentParams() const;
    void pushParamsToWorker();

    void toggleCamera();
    void closeCamera();
    void openImageDialog();
    void loadModelDialog();
    void onFrame();
    void detectOnce();
    void toggleRealtimeDetect();
    void measureOnce();

    void onModelLoaded(bool ok, const QString &modelName, int inW, int inH, const QString &message);
    void onInspectionFinished(const InspectionOutput &out);

    void refreshPreviewByViewMode();
    void refreshDatabaseTable();
    void refreshStatsBanner();
    void exportDatabaseCsv();
    void onHistoryRowDoubleClicked(int row, int col);

    void showMat(const cv::Mat &bgr);
    void rescalePreview();
    void log(const QString &line);
    void logOnce(const QString &line);

    Ui *ui = nullptr;
    QTimer *timer_ = nullptr;
    cv::VideoCapture cap_;
    cv::Mat frame_;                 // 当前原始帧
    QString currentSource_;         // 当前图像来源（文件名或 "camera"）

    cv::Mat lastPreprocessed_;      // 最近一次 OpenCV 预处理结果
    cv::Mat lastAnnotated_;         // 最近一次 YOLO 检测可视化结果

    QPixmap pix_;                   // 预览原图，窗口缩放时按比例重排
    int frameFailures_ = 0;
    bool realtimeDetect_ = false;
    bool modelReady_     = false;
    QSet<QString> onceLogged_;

    vision::RectMeasurer measurer_;

    QThread *workerThread_    = nullptr;
    InspectionWorker *worker_ = nullptr;
    DefectDatabase db_;
    QString snapshotDir_;
    QString autoDumpUiPath_;
};
