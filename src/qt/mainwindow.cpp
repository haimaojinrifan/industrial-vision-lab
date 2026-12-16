#include "mainwindow.h"

#include <QCheckBox>
#include <QComboBox>
#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QFontDatabase>
#include <QFormLayout>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QImage>
#include <QLabel>
#include <QMessageBox>
#include <QPainter>
#include <QPushButton>
#include <QResizeEvent>
#include <QSplitter>
#include <QTabWidget>
#include <QTableWidget>
#include <QTextEdit>
#include <QThread>
#include <QTimer>
#include <QVBoxLayout>

#include <opencv2/core/version.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <sstream>

namespace {

QPixmap makePlaceholder(const QSize &size)
{
    QPixmap pm(size);
    pm.fill(QColor(38, 44, 54));

    QPainter p(&pm);
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setPen(QColor(130, 140, 155));

    QFont f = p.font();
    f.setPointSize(14);
    p.setFont(f);
    p.drawText(pm.rect(), Qt::AlignCenter, QStringLiteral("预览区（暂无图像）"));
    p.end();
    return pm;
}

QString findDataFile(const QString &relPath)
{
    const QString appDir = QCoreApplication::applicationDirPath();
    const QStringList candidates{
        QDir(appDir).filePath(QStringLiteral("../../data/") + relPath),
        QDir(appDir).filePath(QStringLiteral("../data/") + relPath),
        QDir(appDir).filePath(QStringLiteral("data/") + relPath),
        QDir::current().filePath(QStringLiteral("data/") + relPath),
    };
    for (const QString &c : candidates) {
        if (QFileInfo::exists(c))
            return QFileInfo(c).absoluteFilePath();
    }
    return QString();
}

QString resolveDataRoot()
{
    const QString appDir = QCoreApplication::applicationDirPath();
    const QStringList candidates{
        QDir(appDir).filePath(QStringLiteral("../../data")),
        QDir(appDir).filePath(QStringLiteral("../data")),
        QDir::current().filePath(QStringLiteral("data")),
    };
    for (const QString &c : candidates) {
        if (QDir(c).exists())
            return QDir(c).absolutePath();
    }
    return QDir(appDir).filePath(QStringLiteral("data"));
}

QString formatDetectionSummary(const std::vector<vision::Detection> &dets)
{
    if (dets.empty())
        return QStringLiteral("无缺陷");

    QStringList parts;
    const int limit = std::min<int>(static_cast<int>(dets.size()), 5);
    for (int i = 0; i < limit; ++i) {
        parts << QStringLiteral("%1(%2)")
                     .arg(QString::fromStdString(dets[i].className))
                     .arg(dets[i].confidence, 0, 'f', 2);
    }
    if (static_cast<int>(dets.size()) > limit)
        parts << QStringLiteral("+%1").arg(static_cast<int>(dets.size()) - limit);
    return parts.join(QStringLiteral(", "));
}

} // namespace

MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent)
    , ui(new Ui)
{
    setWindowTitle(QStringLiteral("工业零件缺陷检测系统 · OpenCV + ONNX Runtime YOLO + Qt 多线程 + SQLite"));
    resize(1340, 820);

    timer_ = new QTimer(this);
    timer_->setInterval(33); // ~30 fps
    connect(timer_, &QTimer::timeout, this, &MainWindow::onFrame);

    buildUi();
    buildConnections();
    initDatabase();
    initWorkerThread();

    log(QStringLiteral("系统就绪：Qt " QT_VERSION_STR " / OpenCV " CVAUX_STR(CV_VERSION_MAJOR) "."
                       CVAUX_STR(CV_VERSION_MINOR) "." CVAUX_STR(CV_VERSION_REVISION)
                       " / ONNX Runtime + SQLite"));

    autoLoadDefaultModel();

    const QString sample = findDataFile(QStringLiteral("samples/calib_imgs/view_00.png"));
    if (sample.isEmpty())
        log(QStringLiteral("未找到默认示例图 data/samples/calib_imgs/view_00.png，可点击“打开图片”加载测试图"));
    else
        loadImage(sample);
}

MainWindow::~MainWindow()
{
    closeCamera();
    if (workerThread_) {
        workerThread_->quit();
        workerThread_->wait(3000);
    }
    db_.close();
    delete ui;
}

void MainWindow::buildUi()
{
    auto *central = new QWidget(this);

    // ===== 左侧：状态栏 + 预览区 =====
    auto *leftPanel = new QWidget(central);
    auto *leftLayout = new QVBoxLayout(leftPanel);
    leftLayout->setContentsMargins(0, 0, 0, 0);

    auto *topBar = new QHBoxLayout;
    ui->statusBanner = new QLabel(QStringLiteral("待机 · 等待检测"), leftPanel);
    ui->statusBanner->setStyleSheet(
        QStringLiteral("QLabel { background-color: #2c3e50; color: #ecf0f1; "
                       "font-weight: bold; font-size: 14px; padding: 6px 12px; border-radius: 4px; }"));

    ui->comboViewMode = new QComboBox(leftPanel);
    ui->comboViewMode->addItem(QStringLiteral("视图：检测结果 (YOLO + 预处理)"));
    ui->comboViewMode->addItem(QStringLiteral("视图：传统 OpenCV 预处理图"));
    ui->comboViewMode->addItem(QStringLiteral("视图：原始输入图"));

    topBar->addWidget(ui->statusBanner, 1);
    topBar->addWidget(ui->comboViewMode);

    ui->preview = new QLabel(leftPanel);
    ui->preview->setMinimumSize(640, 480);
    ui->preview->setAlignment(Qt::AlignCenter);
    ui->preview->setStyleSheet(QStringLiteral("QLabel { background-color: #20252d; border: 1px solid #3c4654; }"));
    ui->preview->setPixmap(makePlaceholder(QSize(960, 640)));

    leftLayout->addLayout(topBar);
    leftLayout->addWidget(ui->preview, 1);

    // ===== 右侧：统计看板 + 参数控制 + SQLite 记录表 / 日志 =====
    auto *rightPanel = new QWidget(central);
    auto *rightLayout = new QVBoxLayout(rightPanel);
    rightLayout->setContentsMargins(0, 0, 0, 0);

    // 1. 统计看板
    auto *statsGroup = new QGroupBox(QStringLiteral("实时良率看板（SQLite 累计）"), rightPanel);
    auto *statsGrid = new QGridLayout(statsGroup);
    ui->lblStatTotal   = new QLabel(QStringLiteral("总数: 0"), statsGroup);
    ui->lblStatOk      = new QLabel(QStringLiteral("OK: 0"), statsGroup);
    ui->lblStatNg      = new QLabel(QStringLiteral("NG: 0"), statsGroup);
    ui->lblStatYield   = new QLabel(QStringLiteral("良率: 100.0%"), statsGroup);
    ui->lblStatLatency = new QLabel(QStringLiteral("平均耗时: 0.0 ms"), statsGroup);

    ui->lblStatOk->setStyleSheet(QStringLiteral("color: #27ae60; font-weight: bold;"));
    ui->lblStatNg->setStyleSheet(QStringLiteral("color: #e74c3c; font-weight: bold;"));
    ui->lblStatYield->setStyleSheet(QStringLiteral("color: #2980b9; font-weight: bold;"));

    statsGrid->addWidget(ui->lblStatTotal,   0, 0);
    statsGrid->addWidget(ui->lblStatOk,      0, 1);
    statsGrid->addWidget(ui->lblStatNg,      0, 2);
    statsGrid->addWidget(ui->lblStatYield,   1, 0);
    statsGrid->addWidget(ui->lblStatLatency, 1, 1, 1, 2);
    rightLayout->addWidget(statsGroup);

    // 2. 模型与预处理参数
    auto *cfgGroup = new QGroupBox(QStringLiteral("算法管线配置（OpenCV 预处理 + ONNX YOLO）"), rightPanel);
    auto *cfgLayout = new QFormLayout(cfgGroup);

    auto *modelRow = new QHBoxLayout;
    ui->lblModelInfo = new QLabel(QStringLiteral("未加载模型"), cfgGroup);
    ui->lblModelInfo->setWordWrap(true);
    ui->btnLoadModel = new QPushButton(QStringLiteral("加载 ONNX 模型..."), cfgGroup);
    modelRow->addWidget(ui->lblModelInfo, 1);
    modelRow->addWidget(ui->btnLoadModel);
    cfgLayout->addRow(QStringLiteral("模型:"), modelRow);

    ui->comboDenoise = new QComboBox(cfgGroup);
    ui->comboDenoise->addItem(QStringLiteral("关闭去噪"), static_cast<int>(vision::DenoiseMode::None));
    ui->comboDenoise->addItem(QStringLiteral("高斯滤波 (3x3)"), static_cast<int>(vision::DenoiseMode::Gaussian));
    ui->comboDenoise->addItem(QStringLiteral("双边滤波 (保边去噪)"), static_cast<int>(vision::DenoiseMode::Bilateral));
    ui->comboDenoise->setCurrentIndex(1);
    cfgLayout->addRow(QStringLiteral("去噪算子:"), ui->comboDenoise);

    auto *preChecks = new QHBoxLayout;
    ui->chkClahe       = new QCheckBox(QStringLiteral("Lab-CLAHE 光照均衡"), cfgGroup);
    ui->chkSharpen     = new QCheckBox(QStringLiteral("Unsharp 划痕锐化"), cfgGroup);
    ui->chkRectMeasure = new QCheckBox(QStringLiteral("联动矩形尺寸测量"), cfgGroup);
    ui->chkClahe->setChecked(true);
    preChecks->addWidget(ui->chkClahe);
    preChecks->addWidget(ui->chkSharpen);
    preChecks->addWidget(ui->chkRectMeasure);
    cfgLayout->addRow(QStringLiteral("增强/测量:"), preChecks);

    auto *threshRow = new QHBoxLayout;
    ui->spinConf = new QDoubleSpinBox(cfgGroup);
    ui->spinConf->setRange(0.05, 0.95);
    ui->spinConf->setSingleStep(0.05);
    ui->spinConf->setValue(0.35);

    ui->spinNms = new QDoubleSpinBox(cfgGroup);
    ui->spinNms->setRange(0.10, 0.90);
    ui->spinNms->setSingleStep(0.05);
    ui->spinNms->setValue(0.45);

    threshRow->addWidget(new QLabel(QStringLiteral("Conf:"), cfgGroup));
    threshRow->addWidget(ui->spinConf);
    threshRow->addWidget(new QLabel(QStringLiteral("NMS:"), cfgGroup));
    threshRow->addWidget(ui->spinNms);
    threshRow->addStretch(1);
    cfgLayout->addRow(QStringLiteral("阈值:"), threshRow);

    auto *dbChecks = new QHBoxLayout;
    ui->chkAutoSaveDb = new QCheckBox(QStringLiteral("自动写入 SQLite 数据库"), cfgGroup);
    ui->chkSaveNgSnap = new QCheckBox(QStringLiteral("NG 自动存图"), cfgGroup);
    ui->chkAutoSaveDb->setChecked(true);
    ui->chkSaveNgSnap->setChecked(true);
    dbChecks->addWidget(ui->chkAutoSaveDb);
    dbChecks->addWidget(ui->chkSaveNgSnap);
    dbChecks->addStretch(1);
    cfgLayout->addRow(QStringLiteral("持久化:"), dbChecks);

    rightLayout->addWidget(cfgGroup);

    // 3. 标签页：SQLite 历史记录表 + 运行日志
    auto *tabs = new QTabWidget(rightPanel);

    // Tab 1: SQLite 缺陷记录表
    auto *dbTab = new QWidget(tabs);
    auto *dbLayout = new QVBoxLayout(dbTab);
    auto *dbToolBar = new QHBoxLayout;
    ui->comboDbFilter = new QComboBox(dbTab);
    ui->comboDbFilter->addItem(QStringLiteral("全部记录"), QString());
    ui->comboDbFilter->addItem(QStringLiteral("仅 NG 缺陷"), QStringLiteral("NG"));
    ui->comboDbFilter->addItem(QStringLiteral("仅 OK 良品"), QStringLiteral("OK"));

    ui->btnRefreshDb = new QPushButton(QStringLiteral("刷新"), dbTab);
    ui->btnExportCsv = new QPushButton(QStringLiteral("导出 CSV"), dbTab);
    dbToolBar->addWidget(ui->comboDbFilter);
    dbToolBar->addWidget(ui->btnRefreshDb);
    dbToolBar->addWidget(ui->btnExportCsv);
    dbToolBar->addStretch(1);

    ui->tableDb = new QTableWidget(0, 7, dbTab);
    ui->tableDb->setHorizontalHeaderLabels({
        QStringLiteral("ID"),
        QStringLiteral("时间"),
        QStringLiteral("结果"),
        QStringLiteral("缺陷数"),
        QStringLiteral("缺陷摘要"),
        QStringLiteral("耗时(ms)"),
        QStringLiteral("来源")
    });
    ui->tableDb->setEditTriggers(QAbstractItemView::NoEditTriggers);
    ui->tableDb->setSelectionBehavior(QAbstractItemView::SelectRows);
    ui->tableDb->setAlternatingRowColors(true);
    ui->tableDb->horizontalHeader()->setStretchLastSection(true);
    ui->tableDb->verticalHeader()->setVisible(false);

    dbLayout->addLayout(dbToolBar);
    dbLayout->addWidget(ui->tableDb, 1);
    tabs->addTab(dbTab, QStringLiteral("缺陷数据库记录 (SQLite)"));

    // Tab 2: 运行日志
    auto *logTab = new QWidget(tabs);
    auto *logLayout = new QVBoxLayout(logTab);
    ui->log = new QTextEdit(logTab);
    ui->log->setReadOnly(true);
    ui->log->setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));
    logLayout->addWidget(ui->log);
    tabs->addTab(logTab, QStringLiteral("运行日志"));

    rightLayout->addWidget(tabs, 1);

    // 左右分割器
    auto *splitter = new QSplitter(Qt::Horizontal, central);
    splitter->addWidget(leftPanel);
    splitter->addWidget(rightPanel);
    splitter->setStretchFactor(0, 3);
    splitter->setStretchFactor(1, 2);

    // ===== 底部操作按钮栏 =====
    ui->btnOpenCamera = new QPushButton(QStringLiteral("打开相机"), central);
    ui->btnOpenImage  = new QPushButton(QStringLiteral("打开图片..."), central);
    ui->btnDetectOnce = new QPushButton(QStringLiteral("单次检测 (全闭环)"), central);
    ui->btnRealtime   = new QPushButton(QStringLiteral("开启实时检测 (多线程)"), central);
    ui->btnMeasure    = new QPushButton(QStringLiteral("仅传统尺寸测量"), central);

    ui->btnDetectOnce->setStyleSheet(QStringLiteral("QPushButton { font-weight: bold; padding: 6px 14px; }"));
    ui->btnRealtime->setCheckable(true);

    auto *bottom = new QHBoxLayout;
    bottom->addWidget(ui->btnOpenCamera);
    bottom->addWidget(ui->btnOpenImage);
    bottom->addWidget(ui->btnDetectOnce);
    bottom->addWidget(ui->btnRealtime);
    bottom->addWidget(ui->btnMeasure);
    bottom->addStretch(1);

    auto *root = new QVBoxLayout(central);
    root->addWidget(splitter, 1);
    root->addLayout(bottom);

    setCentralWidget(central);
}

void MainWindow::buildConnections()
{
    connect(ui->btnOpenCamera, &QPushButton::clicked, this, &MainWindow::toggleCamera);
    connect(ui->btnOpenImage,  &QPushButton::clicked, this, &MainWindow::openImageDialog);
    connect(ui->btnDetectOnce, &QPushButton::clicked, this, &MainWindow::detectOnce);
    connect(ui->btnRealtime,   &QPushButton::clicked, this, &MainWindow::toggleRealtimeDetect);
    connect(ui->btnMeasure,    &QPushButton::clicked, this, &MainWindow::measureOnce);
    connect(ui->btnLoadModel,  &QPushButton::clicked, this, &MainWindow::loadModelDialog);

    connect(ui->comboViewMode, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, [this](int) { refreshPreviewByViewMode(); });

    connect(ui->comboDenoise, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, [this](int) { pushParamsToWorker(); });
    connect(ui->chkClahe,       &QCheckBox::toggled, this, [this](bool) { pushParamsToWorker(); });
    connect(ui->chkSharpen,     &QCheckBox::toggled, this, [this](bool) { pushParamsToWorker(); });
    connect(ui->chkRectMeasure, &QCheckBox::toggled, this, [this](bool) { pushParamsToWorker(); });
    connect(ui->spinConf, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
            this, [this](double) { pushParamsToWorker(); });
    connect(ui->spinNms, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
            this, [this](double) { pushParamsToWorker(); });

    connect(ui->comboDbFilter, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, [this](int) { refreshDatabaseTable(); });
    connect(ui->btnRefreshDb, &QPushButton::clicked, this, &MainWindow::refreshDatabaseTable);
    connect(ui->btnExportCsv, &QPushButton::clicked, this, &MainWindow::exportDatabaseCsv);
    connect(ui->tableDb, &QTableWidget::cellDoubleClicked,
            this, &MainWindow::onHistoryRowDoubleClicked);
}

void MainWindow::initWorkerThread()
{
    workerThread_ = new QThread(this);
    worker_ = new InspectionWorker();
    worker_->moveToThread(workerThread_);

    connect(workerThread_, &QThread::finished, worker_, &QObject::deleteLater);
    connect(worker_, &InspectionWorker::modelLoaded, this, &MainWindow::onModelLoaded);
    connect(worker_, &InspectionWorker::inspectionFinished, this, &MainWindow::onInspectionFinished);

    worker_->setParams(currentParams());
    workerThread_->start();
}

void MainWindow::initDatabase()
{
    const QString dataRoot = resolveDataRoot();
    snapshotDir_ = QDir(dataRoot).filePath(QStringLiteral("snapshots"));
    QDir().mkpath(snapshotDir_);

    const QString dbPath = QDir(dataRoot).filePath(QStringLiteral("defects.db"));
    QString err;
    if (db_.open(dbPath, &err)) {
        log(QStringLiteral("SQLite 数据库已连接：%1").arg(dbPath));
        refreshDatabaseTable();
        refreshStatsBanner();
    } else {
        log(QStringLiteral("SQLite 数据库打开失败：%1").arg(err));
    }
}

void MainWindow::autoLoadDefaultModel()
{
    QString onnxPath   = findDataFile(QStringLiteral("models/neu_det_yolov8n.onnx"));
    QString labelsPath = findDataFile(QStringLiteral("models/neu_det.names"));

    if (onnxPath.isEmpty()) {
        onnxPath   = findDataFile(QStringLiteral("models/yolov8n.onnx"));
        labelsPath = findDataFile(QStringLiteral("models/coco.names"));
    }

    if (onnxPath.isEmpty()) {
        ui->lblModelInfo->setText(QStringLiteral("未找到默认模型 data/models/neu_det_yolov8n.onnx"));
        log(QStringLiteral("未找到默认模型，请点击“加载 ONNX 模型”选择"));
        return;
    }

    ui->lblModelInfo->setText(QStringLiteral("正在后台加载 %1 ...").arg(QFileInfo(onnxPath).fileName()));
    QMetaObject::invokeMethod(worker_, "loadModel", Qt::QueuedConnection,
                              Q_ARG(QString, onnxPath),
                              Q_ARG(QString, labelsPath));
}

InspectionParams MainWindow::currentParams() const
{
    InspectionParams p;
    p.preprocess.denoiseMode = static_cast<vision::DenoiseMode>(ui->comboDenoise->currentData().toInt());
    p.preprocess.enableClahe = ui->chkClahe->isChecked();
    p.preprocess.enableSharpen = ui->chkSharpen->isChecked();
    p.confThreshold = static_cast<float>(ui->spinConf->value());
    p.nmsThreshold  = static_cast<float>(ui->spinNms->value());
    p.runRectMeasure = ui->chkRectMeasure->isChecked();
    return p;
}

void MainWindow::pushParamsToWorker()
{
    if (worker_)
        worker_->setParams(currentParams());
}

bool MainWindow::loadImage(const QString &path)
{
    const cv::Mat img = cv::imread(path.toStdString(), cv::IMREAD_COLOR);
    if (img.empty()) {
        log(QStringLiteral("读图失败：%1").arg(path));
        return false;
    }

    frame_ = img;
    currentSource_ = QFileInfo(path).fileName();
    lastPreprocessed_.release();
    lastAnnotated_.release();

    showMat(img);
    log(QStringLiteral("已载入图像 %1（%2x%3）")
            .arg(path).arg(img.cols).arg(img.rows));
    return true;
}

void MainWindow::openImageDialog()
{
    const QString path = QFileDialog::getOpenFileName(
        this, QStringLiteral("选择待检测图像"),
        resolveDataRoot(),
        QStringLiteral("图像文件 (*.png *.jpg *.jpeg *.bmp *.tif);;所有文件 (*.*)"));
    if (path.isEmpty()) return;

    if (cap_.isOpened())
        closeCamera();

    if (loadImage(path) && modelReady_) {
        detectOnce();
    }
}

void MainWindow::loadModelDialog()
{
    const QString onnxPath = QFileDialog::getOpenFileName(
        this, QStringLiteral("选择 YOLO ONNX 模型"),
        QDir(resolveDataRoot()).filePath(QStringLiteral("models")),
        QStringLiteral("ONNX 模型 (*.onnx);;所有文件 (*.*)"));
    if (onnxPath.isEmpty()) return;

    // 自动寻找同目录下的 .names / .txt 类别表
    QFileInfo fi(onnxPath);
    QString labelsPath;
    const QStringList labelCandidates{
        fi.dir().filePath(fi.completeBaseName() + QStringLiteral(".names")),
        fi.dir().filePath(fi.completeBaseName() + QStringLiteral(".txt")),
        fi.dir().filePath(QStringLiteral("classes.txt")),
        fi.dir().filePath(QStringLiteral("coco.names")),
    };
    for (const QString &c : labelCandidates) {
        if (QFileInfo::exists(c)) {
            labelsPath = c;
            break;
        }
    }

    ui->lblModelInfo->setText(QStringLiteral("正在加载 %1 ...").arg(fi.fileName()));
    QMetaObject::invokeMethod(worker_, "loadModel", Qt::QueuedConnection,
                              Q_ARG(QString, onnxPath),
                              Q_ARG(QString, labelsPath));
}

void MainWindow::toggleCamera()
{
    if (cap_.isOpened()) {
        closeCamera();
        return;
    }

    if (!cap_.open(0, cv::CAP_DSHOW)) {
        cap_.release();
        cap_.open(0);
    }

    if (!cap_.isOpened()) {
        log(QStringLiteral("打不开相机（索引 0）——检查设备是否被占用"));
        return;
    }

    cap_.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    cap_.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
    cap_.set(cv::CAP_PROP_AUTO_EXPOSURE, 0);
    cap_.set(cv::CAP_PROP_EXPOSURE, -3);

    for (int i = 0; i < 10; ++i) {
        cv::Mat warm;
        cap_.read(warm);
    }

    frameFailures_ = 0;
    currentSource_ = QStringLiteral("camera");
    timer_->start();
    ui->btnOpenCamera->setText(QStringLiteral("关闭相机"));
    log(QStringLiteral("相机已打开：%1x%2，QTimer %3 ms 拉帧")
            .arg(static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_WIDTH)))
            .arg(static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_HEIGHT)))
            .arg(timer_->interval()));
}

void MainWindow::closeCamera()
{
    if (timer_)
        timer_->stop();

    if (realtimeDetect_) {
        realtimeDetect_ = false;
        if (ui && ui->btnRealtime) {
            ui->btnRealtime->setChecked(false);
            ui->btnRealtime->setText(QStringLiteral("开启实时检测 (多线程)"));
        }
    }

    if (cap_.isOpened()) {
        cap_.release();
        log(QStringLiteral("相机已关闭"));
    }
    if (ui && ui->btnOpenCamera)
        ui->btnOpenCamera->setText(QStringLiteral("打开相机"));
}

void MainWindow::onFrame()
{
    cv::Mat fresh;
    if (!cap_.read(fresh) || fresh.empty()) {
        if (++frameFailures_ > 30) {
            log(QStringLiteral("连续读帧失败，自动关闭相机"));
            closeCamera();
        }
        return;
    }

    frameFailures_ = 0;
    frame_ = fresh.clone();
    currentSource_ = QStringLiteral("camera");

    if (realtimeDetect_ && modelReady_ && worker_) {
        // 实时检测模式：异步投递给后台线程，忙时丢帧避免堆积；
        // 为避免每秒写入 30 条数据库记录，实时流默认只在 NG 时写库或由开关控制
        worker_->submitFrame(frame_, currentSource_, false, true);
    } else {
        showMat(frame_);
    }
}

void MainWindow::detectOnce()
{
    if (frame_.empty()) {
        log(QStringLiteral("当前没有可检测的图像"));
        return;
    }
    if (!modelReady_) {
        log(QStringLiteral("模型尚未就绪，请先加载 ONNX 模型"));
        return;
    }

    pushParamsToWorker();
    const bool saveToDb = ui->chkAutoSaveDb->isChecked();
    worker_->submitFrame(frame_, currentSource_.isEmpty() ? QStringLiteral("image") : currentSource_,
                         saveToDb, false);
}

void MainWindow::toggleRealtimeDetect()
{
    if (!modelReady_) {
        ui->btnRealtime->setChecked(false);
        log(QStringLiteral("模型尚未就绪，无法开启实时检测"));
        return;
    }
    if (!cap_.isOpened()) {
        ui->btnRealtime->setChecked(false);
        log(QStringLiteral("请先打开相机再开启实时多线程检测"));
        return;
    }

    realtimeDetect_ = ui->btnRealtime->isChecked();
    ui->btnRealtime->setText(realtimeDetect_
                                 ? QStringLiteral("停止实时检测")
                                 : QStringLiteral("开启实时检测 (多线程)"));
    log(realtimeDetect_ ? QStringLiteral("已开启多线程实时检测") : QStringLiteral("已停止多线程实时检测"));
}

void MainWindow::measureOnce()
{
    if (frame_.empty()) {
        log(QStringLiteral("还没有图像可测"));
        return;
    }

    vision::RectResult r;
    const bool ok = measurer_.measure(frame_, r);

    if (!ok) {
        log(QStringLiteral("传统测量失败：未找到合格矩形"));
        if (!r.notes.empty())
            log(QStringLiteral("notes: %1").arg(QString::fromStdString(r.notes)));
        return;
    }

    std::ostringstream os;
    measurer_.report(r, os, "QT");
    log(QString::fromStdString(os.str()).trimmed());

    if (!r.notes.empty())
        log(QStringLiteral("notes: %1").arg(QString::fromStdString(r.notes)));

    if (!r.vis.empty())
        showMat(r.vis);
}

void MainWindow::enableAutoSnapshotAndQuit(const QString &savePath)
{
    autoDumpUiPath_ = savePath;
    if (frame_.empty()) {
        // 生成一张带模拟划痕/斑点的金属工件测试图，保证无外部示例图也能演示完整闭环
        cv::Mat synth(480, 640, CV_8UC3, cv::Scalar(185, 190, 195));
        for (int y = 0; y < synth.rows; ++y) {
            cv::Vec3b *row = synth.ptr<cv::Vec3b>(y);
            for (int x = 0; x < synth.cols; ++x) {
                const int grad = static_cast<int>((x * 45.0 / synth.cols) - 22.0);
                for (int c = 0; c < 3; ++c)
                    row[x][c] = cv::saturate_cast<uchar>(row[x][c] + grad);
            }
        }
        cv::rectangle(synth, cv::Rect(110, 90, 420, 300), cv::Scalar(118, 122, 126), cv::FILLED);
        cv::rectangle(synth, cv::Rect(110, 90, 420, 300), cv::Scalar(75, 78, 82), 2);
        cv::line(synth, cv::Point(180, 290), cv::Point(390, 255), cv::Scalar(58, 60, 62), 3, cv::LINE_AA);
        cv::circle(synth, cv::Point(290, 180), 12, cv::Scalar(65, 65, 68), cv::FILLED);
        cv::circle(synth, cv::Point(440, 230), 7, cv::Scalar(225, 225, 230), cv::FILLED);
        frame_ = synth;
        currentSource_ = QStringLiteral("synthetic_part.png");
        showMat(frame_);
    }
    if (modelReady_) {
        QTimer::singleShot(150, this, &MainWindow::detectOnce);
    }
}

void MainWindow::onModelLoaded(bool ok, const QString &modelName, int inW, int inH, const QString &message)
{
    modelReady_ = ok;
    log(message);
    if (ok) {
        ui->lblModelInfo->setText(QStringLiteral("%1 (%2x%3)").arg(modelName).arg(inW).arg(inH));
        ui->lblModelInfo->setStyleSheet(QStringLiteral("color: #27ae60; font-weight: bold;"));
        if (!autoDumpUiPath_.isEmpty() && !frame_.empty()) {
            QTimer::singleShot(150, this, &MainWindow::detectOnce);
        }
    } else {
        ui->lblModelInfo->setText(QStringLiteral("模型加载失败"));
        ui->lblModelInfo->setStyleSheet(QStringLiteral("color: #e74c3c; font-weight: bold;"));
    }
}

void MainWindow::onInspectionFinished(const InspectionOutput &out)
{
    if (!out.ok) {
        logOnce(QStringLiteral("检测异常：%1").arg(out.error));
        return;
    }

    lastPreprocessed_ = out.preprocessedImage;
    lastAnnotated_    = out.annotatedImage;
    refreshPreviewByViewMode();

    const bool isNg = !out.detections.empty();
    const QString statusStr = isNg ? QStringLiteral("NG") : QStringLiteral("OK");
    const QString summary = formatDetectionSummary(out.detections);

    ui->statusBanner->setText(
        QStringLiteral("%1 | 检出 %2 处 | 预处理 %3 ms + 推理 %4 ms = 总计 %5 ms (%6)")
            .arg(statusStr)
            .arg(static_cast<int>(out.detections.size()))
            .arg(out.preprocessMs, 0, 'f', 1)
            .arg(out.inferMs, 0, 'f', 1)
            .arg(out.totalMs, 0, 'f', 1)
            .arg(out.preprocessSummary));

    ui->statusBanner->setStyleSheet(
        isNg
            ? QStringLiteral("QLabel { background-color: #c0392b; color: #ffffff; "
                             "font-weight: bold; font-size: 14px; padding: 6px 12px; border-radius: 4px; }")
            : QStringLiteral("QLabel { background-color: #27ae60; color: #ffffff; "
                             "font-weight: bold; font-size: 14px; padding: 6px 12px; border-radius: 4px; }"));

    // 写入 SQLite 数据库（单次检测始终按开关写库；实时流中若检出 NG 且开启自动写库也可记录）
    const bool shouldPersist = out.saveToDb || (realtimeDetect_ && isNg && ui->chkAutoSaveDb->isChecked());
    if (shouldPersist && db_.isOpen()) {
        QString snapPath;
        if (isNg && ui->chkSaveNgSnap->isChecked() && !out.annotatedImage.empty()) {
            const QString fname = QStringLiteral("NG_%1.png")
                                      .arg(QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd_HHmmss_zzz")));
            snapPath = QDir(snapshotDir_).filePath(fname);
            cv::imwrite(snapPath.toStdString(), out.annotatedImage);
        }

        InspectionRecord rec;
        rec.timestamp    = out.timestamp;
        rec.source       = out.source;
        rec.status       = statusStr;
        rec.defectCount  = static_cast<int>(out.detections.size());
        rec.summary      = summary;
        rec.preprocessMs = out.preprocessMs;
        rec.inferMs      = out.inferMs;
        rec.totalMs      = out.totalMs;
        rec.rectLongPx   = out.rectLongPx;
        rec.rectShortPx  = out.rectShortPx;
        rec.modelName    = out.modelName;
        rec.snapshotPath = snapPath;

        QString dbErr;
        const qint64 rowId = db_.insertInspection(rec, out.detections, &dbErr);
        if (rowId > 0) {
            log(QStringLiteral("[DB #%1] %2 | 检出=%3 (%4) | pre=%5ms infer=%6ms total=%7ms")
                    .arg(rowId)
                    .arg(statusStr)
                    .arg(rec.defectCount)
                    .arg(summary)
                    .arg(out.preprocessMs, 0, 'f', 1)
                    .arg(out.inferMs, 0, 'f', 1)
                    .arg(out.totalMs, 0, 'f', 1));
            refreshDatabaseTable();
            refreshStatsBanner();
        } else {
            log(QStringLiteral("写入 SQLite 失败：%1").arg(dbErr));
        }
    } else if (!realtimeDetect_) {
        log(QStringLiteral("[检测] %1 | 检出=%2 (%3) | total=%4ms")
                .arg(statusStr)
                .arg(static_cast<int>(out.detections.size()))
                .arg(summary)
                .arg(out.totalMs, 0, 'f', 1));
    }

    if (!autoDumpUiPath_.isEmpty()) {
        const QString dumpPath = autoDumpUiPath_;
        autoDumpUiPath_.clear();
        QTimer::singleShot(250, this, [this, dumpPath]() {
            QDir().mkpath(QFileInfo(dumpPath).absolutePath());
            this->grab().save(dumpPath);
            QCoreApplication::quit();
        });
    }
}

void MainWindow::refreshPreviewByViewMode()
{
    const int mode = ui->comboViewMode ? ui->comboViewMode->currentIndex() : 0;
    if (mode == 0 && !lastAnnotated_.empty()) {
        showMat(lastAnnotated_);
    } else if (mode == 1 && !lastPreprocessed_.empty()) {
        showMat(lastPreprocessed_);
    } else if (!frame_.empty()) {
        showMat(frame_);
    }
}

void MainWindow::refreshDatabaseTable()
{
    if (!db_.isOpen() || !ui->tableDb) return;

    const QString filter = ui->comboDbFilter ? ui->comboDbFilter->currentData().toString() : QString();
    const QVector<InspectionRecord> rows = db_.queryRecent(200, filter);

    ui->tableDb->setRowCount(rows.size());
    for (int i = 0; i < rows.size(); ++i) {
        const auto &r = rows[i];
        auto *idItem = new QTableWidgetItem(QString::number(r.id));
        idItem->setData(Qt::UserRole, r.snapshotPath);

        auto *stItem = new QTableWidgetItem(r.status);
        stItem->setForeground(r.status == QStringLiteral("NG") ? QColor(220, 53, 69) : QColor(40, 167, 69));

        ui->tableDb->setItem(i, 0, idItem);
        ui->tableDb->setItem(i, 1, new QTableWidgetItem(r.timestamp));
        ui->tableDb->setItem(i, 2, stItem);
        ui->tableDb->setItem(i, 3, new QTableWidgetItem(QString::number(r.defectCount)));
        ui->tableDb->setItem(i, 4, new QTableWidgetItem(r.summary));
        ui->tableDb->setItem(i, 5, new QTableWidgetItem(QString::number(r.totalMs, 'f', 1)));
        ui->tableDb->setItem(i, 6, new QTableWidgetItem(r.source));
    }
    ui->tableDb->resizeColumnsToContents();
}

void MainWindow::refreshStatsBanner()
{
    if (!db_.isOpen()) return;
    const DatabaseStats st = db_.queryStats();
    ui->lblStatTotal->setText(QStringLiteral("总数: %1").arg(st.totalCount));
    ui->lblStatOk->setText(QStringLiteral("OK: %1").arg(st.okCount));
    ui->lblStatNg->setText(QStringLiteral("NG: %1").arg(st.ngCount));
    ui->lblStatYield->setText(QStringLiteral("良率: %1%").arg(st.yieldRate, 0, 'f', 1));
    ui->lblStatLatency->setText(QStringLiteral("平均耗时: %1 ms").arg(st.avgTotalMs, 0, 'f', 1));
}

void MainWindow::exportDatabaseCsv()
{
    if (!db_.isOpen()) return;
    const QString defaultPath = QDir(resolveDataRoot()).filePath(
        QStringLiteral("defects_export_%1.csv")
            .arg(QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd_HHmmss"))));

    const QString path = QFileDialog::getSaveFileName(
        this, QStringLiteral("导出缺陷记录 CSV"), defaultPath, QStringLiteral("CSV 文件 (*.csv)"));
    if (path.isEmpty()) return;

    QString err;
    if (db_.exportCsv(path, &err)) {
        log(QStringLiteral("已导出 CSV：%1").arg(path));
        QMessageBox::information(this, QStringLiteral("导出成功"),
                                 QStringLiteral("缺陷记录已导出至：\n%1").arg(path));
    } else {
        log(QStringLiteral("导出 CSV 失败：%1").arg(err));
    }
}

void MainWindow::onHistoryRowDoubleClicked(int row, int)
{
    auto *item = ui->tableDb->item(row, 0);
    if (!item) return;
    const QString snap = item->data(Qt::UserRole).toString();
    if (snap.isEmpty() || !QFileInfo::exists(snap)) {
        log(QStringLiteral("该记录无关联 NG 截图"));
        return;
    }
    const cv::Mat img = cv::imread(snap.toStdString(), cv::IMREAD_COLOR);
    if (!img.empty()) {
        showMat(img);
        log(QStringLiteral("回看历史 NG 截图：%1").arg(snap));
    }
}

void MainWindow::showMat(const cv::Mat &bgr)
{
    if (bgr.empty())
        return;

    cv::Mat show;
    switch (bgr.type()) {
    case CV_8UC3:
        show = bgr;
        break;
    case CV_8UC4:
        cv::cvtColor(bgr, show, cv::COLOR_BGRA2BGR);
        break;
    case CV_8UC1:
        cv::cvtColor(bgr, show, cv::COLOR_GRAY2BGR);
        break;
    default:
        logOnce(QStringLiteral("不支持的图像类型 %1").arg(bgr.type()));
        return;
    }

    const int stride = static_cast<int>(show.step);
    const QImage view(show.data, show.cols, show.rows, stride, QImage::Format_BGR888);
    pix_ = QPixmap::fromImage(view);
    rescalePreview();
}

void MainWindow::rescalePreview()
{
    if (pix_.isNull() || !ui->preview)
        return;

    const bool shrinking = ui->preview->width() < pix_.width()
                        || ui->preview->height() < pix_.height();
    ui->preview->setPixmap(pix_.scaled(ui->preview->size(), Qt::KeepAspectRatio,
                                       shrinking ? Qt::SmoothTransformation
                                                 : Qt::FastTransformation));
}

void MainWindow::resizeEvent(QResizeEvent *event)
{
    QMainWindow::resizeEvent(event);
    rescalePreview();
}

void MainWindow::log(const QString &line)
{
    if (ui && ui->log)
        ui->log->append(line);
}

void MainWindow::logOnce(const QString &line)
{
    if (onceLogged_.contains(line))
        return;
    onceLogged_.insert(line);
    log(line);
}
