#pragma once

#include <QMainWindow>
#include <QPixmap>
#include <QSet>
#include <QString>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include "vision/rect_measurer.h"

class QLabel;
class QPushButton;
class QResizeEvent;
class QTextEdit;
class QTimer;

// Qt 界面层：左侧预览、右侧日志、底部两个按钮。
// 相机帧由 QTimer 拉，测量逻辑全在 vision::RectMeasurer 里，本类只做显示与排版。
class MainWindow : public QMainWindow
{
    Q_OBJECT

public:
    explicit MainWindow(QWidget *parent = nullptr);
    ~MainWindow() override;

    // 打开一张静态图（main 里可以用 argv[1] 传进来）
    bool loadImage(const QString &path);

protected:
    void resizeEvent(QResizeEvent *event) override;

private:
    // 暂时不引入 .ui 文件，用一个轻量结构保留 ui->widget 的写法
    struct Ui {
        QLabel *preview = nullptr;
        QTextEdit *log = nullptr;
        QPushButton *btnOpenCamera = nullptr;
        QPushButton *btnMeasure = nullptr;
    };

    void buildUi();
    void buildConnections();

    void toggleCamera();
    void closeCamera();
    void onFrame();
    void measureOnce();

    void showMat(const cv::Mat &bgr);
    void rescalePreview();
    void log(const QString &line);
    void logOnce(const QString &line);

    Ui *ui = nullptr;
    QTimer *timer_ = nullptr;
    cv::VideoCapture cap_;
    cv::Mat frame_;            // 当前用于测量的原始帧
    QPixmap pix_;              // 预览原图，窗口缩放时按比例重排
    int frameFailures_ = 0;
    QSet<QString> onceLogged_;   // 30 Hz 的重复错误只记一次
    vision::RectMeasurer measurer_;
};
