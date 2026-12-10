#include "inspection_worker.h"
#include "mainwindow.h"

#include <QApplication>

int main(int argc, char *argv[])
{
    QApplication app(argc, argv);
    app.setApplicationName(QStringLiteral("industrial_defect_detector"));

    qRegisterMetaType<InspectionOutput>("InspectionOutput");
    qRegisterMetaType<InspectionParams>("InspectionParams");

    MainWindow w;
    if (app.arguments().size() > 1)
        w.loadImage(app.arguments().at(1));
    w.show();

    return app.exec();
}
