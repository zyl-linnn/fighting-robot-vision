#include <BCSH_SI2C.h>
#include <BCSH_UART1.h>
#include <BCSH_UART2.h>
#include <WisdomElement.h>

WisdomElement wisdom_element;

String inputString = "";       // 串口接收缓存
bool stringComplete = false;   // 标记是否收到一整行









void setup() {

  
  Serial.begin(9600);
  delay(1000); // 等待系统稳定

  wisdom_element.Begin();
  wisdom_element.MoveModeSet(0);  // 启用底盘控制
  wisdom_element.RobotMode(2);    // 设置机器人模式（战斗）

  Serial.println("机器人已启动，等待串口指令输入...");
  Serial.println("可输入：qianjin / houtui / zuozhuan / youzhuan / dongzuo0 ~ dongzuo8");
}

void loop() {
  // 只有在真正收到完整有效字符串时才处理
  if (stringComplete && inputString.length() > 0) {
    handleCommand(inputString);
    inputString = "";
    stringComplete = false;
  }
}

void handleCommand(String cmd) {
  cmd.trim();                     // 去除空格和换行
  cmd.toLowerCase();              // 全部转小写，防止大小写不一致

  if (cmd == "qianjin") {
    Serial.println("→ 执行前进");
    wisdom_element.MoveControl(0, 20, 0, 400);
  }
  else if (cmd == "houtui") {
    Serial.println("→ 执行后退");
    wisdom_element.MoveControl(180, 20, 0, 600);
  }
  else if (cmd == "zuozhuan") {
    Serial.println("→ 执行左转");
    wisdom_element.MoveControl(0, 0, 20, 200);
  }
  else if (cmd == "youzhuan") {
    Serial.println("→ 执行右转");
    wisdom_element.MoveControl(0, 0, -20, 200);
  }
  else if (cmd == "zuopingyi") {
    Serial.println("→ 执行左平移");
    wisdom_element.MoveControl(90, 20, 0, 400);
}
else if (cmd.startsWith("dongzuo")) {
    int action = cmd.substring(7).toInt();  // 正确从第7个索引开始
    if (action >= 0 && action <= 8) {
      Serial.print("→ 执行动作：");
      Serial.println(action);
      wisdom_element.MotionSet(action);
    } else {
      Serial.println("× 无效动作编号，应为 0~8");
    }
}

  else {
    Serial.print("× 未识别的指令：");
    Serial.println(cmd);
  }
}

// 串口数据接收函数
void serialEvent() {
  while (Serial.available()) {
    char inChar = (char)Serial.read();

    if (inChar == '\n' || inChar == '\r') {
      if (inputString.length() > 0) {
        stringComplete = true;
      }
    } else {
      inputString += inChar;
    }
  }
}
