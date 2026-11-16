#include "mainwindow.h"

#include <QApplication>

int main(int argc, char *argv[])
{
    QApplication app(argc, argv);
    app.setApplicationName(QStringLiteral("qt_skeleton"));

    MainWindow w;
    if (app.arguments().size() > 1)
        w.loadImage(app.arguments().at(1));
    w.show();

    return app.exec();
}
