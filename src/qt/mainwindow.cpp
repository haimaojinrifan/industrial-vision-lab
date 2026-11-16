#include "mainwindow.h"

#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QFontDatabase>
#include <QHBoxLayout>
#include <QImage>
#include <QLabel>
#include <QPainter>
#include <QPushButton>
#include <QResizeEvent>
#include <QTextEdit>
#include <QTimer>
#include <QVBoxLayout>

#include <opencv2/core/version.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <sstream>

namespace {

// 占位图：不依赖外部图片资源，直接画一块底色 + 提示文字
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

// 源码树里的示例图，按 exe 所在目录和当前工作目录各猜一次
QString findSampleImage()
{
    const QString appDir = QCoreApplication::applicationDirPath();
    const QStringList candidates{
        QDir(appDir).filePath(QStringLiteral("../data/samples/calib_imgs/view_00.png")),
        QDir(appDir).filePath(QStringLiteral("../../data/samples/calib_imgs/view_00.png")),
        QDir(appDir).filePath(QStringLiteral("data/samples/calib_imgs/view_00.png")),
        QDir::current().filePath(QStringLiteral("data/samples/calib_imgs/view_00.png")),
    };

    for (const QString &c : candidates) {
        if (QFileInfo::exists(c))
            return QFileInfo(c).absoluteFilePath();
    }
    return QString();
}

} // namespace

MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent)
    , ui(new Ui)
{
    setWindowTitle(QStringLiteral("工业视觉 · Qt 骨架"));
    resize(1040, 700);

    timer_ = new QTimer(this);
    timer_->setInterval(33);   // ~30 fps
    connect(timer_, &QTimer::timeout, this, &MainWindow::onFrame);

    buildUi();
    buildConnections();

    log(QStringLiteral("就绪：Qt " QT_VERSION_STR " / OpenCV " CVAUX_STR(CV_VERSION_MAJOR) "."
                       CVAUX_STR(CV_VERSION_MINOR) "." CVAUX_STR(CV_VERSION_REVISION)));

    const QString sample = findSampleImage();
    if (sample.isEmpty())
        log(QStringLiteral("没找到示例图 data/samples/calib_imgs/view_00.png"));
    else
        loadImage(sample);
}

MainWindow::~MainWindow()
{
    closeCamera();
    delete ui;
}

void MainWindow::buildUi()
{
    auto *central = new QWidget(this);

    ui->preview = new QLabel(central);
    ui->preview->setMinimumSize(560, 420);
    ui->preview->setAlignment(Qt::AlignCenter);
    ui->preview->setPixmap(makePlaceholder(QSize(1120, 840)));

    ui->log = new QTextEdit(central);
    ui->log->setReadOnly(true);
    ui->log->setMinimumWidth(320);
    ui->log->setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));

    ui->btnOpenCamera = new QPushButton(QStringLiteral("打开相机"), central);
    ui->btnMeasure = new QPushButton(QStringLiteral("测量"), central);

    auto *top = new QHBoxLayout;
    top->addWidget(ui->preview, 3);
    top->addWidget(ui->log, 2);

    auto *bottom = new QHBoxLayout;
    bottom->addWidget(ui->btnOpenCamera);
    bottom->addWidget(ui->btnMeasure);
    bottom->addStretch(1);

    auto *root = new QVBoxLayout(central);
    root->addLayout(top, 1);
    root->addLayout(bottom);

    setCentralWidget(central);
}

void MainWindow::buildConnections()
{
    connect(ui->btnOpenCamera, &QPushButton::clicked, this, &MainWindow::toggleCamera);
    connect(ui->btnMeasure, &QPushButton::clicked, this, &MainWindow::measureOnce);
}

bool MainWindow::loadImage(const QString &path)
{
    const cv::Mat img = cv::imread(path.toStdString(), cv::IMREAD_COLOR);
    if (img.empty()) {
        log(QStringLiteral("读图失败：%1").arg(path));
        return false;
    }

    frame_ = img;
    showMat(img);
    log(QStringLiteral("已载入 %1（%2x%3，step=%4）")
            .arg(path)
            .arg(img.cols)
            .arg(img.rows)
            .arg(static_cast<qulonglong>(img.step)));
    return true;
}

void MainWindow::toggleCamera()
{
    if (cap_.isOpened()) {
        closeCamera();
        return;
    }

    // 先用 DirectShow，失败再退回 OpenCV 默认后端。
    // 第一次 open 失败会留下半开状态，先 release 再换后端重试。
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

    // 测量链路必须手动曝光：自动曝光会让亮度漂移，而亮度直接决定阈值和测量结果
    cap_.set(cv::CAP_PROP_AUTO_EXPOSURE, 0);   // 0 = 手动
    cap_.set(cv::CAP_PROP_EXPOSURE, -3);       // 1/8 s，白卡 max≈192

    // 前 10 帧曝光还在收敛，丢掉别显示
    for (int i = 0; i < 10; ++i) {
        cv::Mat warm;
        cap_.read(warm);
    }

    frameFailures_ = 0;

    // 帧靠 QTimer 拉；这里绝不能调 cv::waitKey，否则会和 Qt 事件循环抢消息
    timer_->start();
    ui->btnOpenCamera->setText(QStringLiteral("关闭相机"));
    log(QStringLiteral("相机已打开：%1x%2，QTimer %3 ms 拉帧")
            .arg(static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_WIDTH)))
            .arg(static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_HEIGHT)))
            .arg(timer_->interval()));

    // 回读一次，后端忽略手动曝光时能立刻看出来（负数 = 该后端不回报）
    const double autoExp = cap_.get(cv::CAP_PROP_AUTO_EXPOSURE);
    const double expVal = cap_.get(cv::CAP_PROP_EXPOSURE);
    log(QStringLiteral("曝光：auto=%1%2，exposure=%3")
            .arg(autoExp, 0, 'g', 6)
            .arg(autoExp < 0 ? QStringLiteral("（后端未回报）") : QString())
            .arg(expVal, 0, 'g', 6));
}

void MainWindow::closeCamera()
{
    if (timer_)
        timer_->stop();

    if (cap_.isOpened()) {
        cap_.release();
        log(QStringLiteral("相机已关闭"));
    }
    if (ui)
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
    // 采集缓冲可能被后端复用，测量帧必须自己持有一份数据
    frame_ = fresh.clone();
    showMat(frame_);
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
        log(QStringLiteral("测量失败：未找到合格矩形"));
        if (!r.notes.empty())
            log(QStringLiteral("notes: %1").arg(QString::fromStdString(r.notes)));
        return;
    }

    // 库只往 ostream 写报告，界面这边再转成 QString 打日志
    std::ostringstream os;
    measurer_.report(r, os, "QT");
    log(QString::fromStdString(os.str()).trimmed());

    if (!r.notes.empty())
        log(QStringLiteral("notes: %1").arg(QString::fromStdString(r.notes)));

    if (!r.vis.empty())
        showMat(r.vis);
}

void MainWindow::showMat(const cv::Mat &bgr)
{
    if (bgr.empty())
        return;

    // "画面不动"不能等于"出错了"：非 8UC3 先转换，真正不支持的才报出来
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
        logOnce(QStringLiteral("不支持的图像类型 %1（depth=%2 channels=%3）")
                        .arg(bgr.type())
                        .arg(bgr.depth())
                        .arg(bgr.channels()));
        return;
    }

    // Format_BGR888 直接按 BGR 顺序取字节，省掉一次 cvtColor；
    // bytesPerLine 用 Mat::step，这样非连续 ROI 也不会错行。
    const int stride = static_cast<int>(show.step);
    const QImage view(show.data, show.cols, show.rows, stride, QImage::Format_BGR888);

    // fromImage 会深拷贝像素，之后 show 被释放也不影响显示
    pix_ = QPixmap::fromImage(view);
    rescalePreview();
}

void MainWindow::rescalePreview()
{
    if (pix_.isNull() || !ui->preview)
        return;

    // 缩小用平滑重采样：最近邻会把边缘变成阶梯，预览会误导边缘质量判断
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
    ui->log->append(line);
}

void MainWindow::logOnce(const QString &line)
{
    if (onceLogged_.contains(line))
        return;
    onceLogged_.insert(line);
    log(line);
}

