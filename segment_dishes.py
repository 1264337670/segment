import cv2
import numpy as np
import os
import glob

def sort_contours_grid(cnts, boundingBoxes):
    """
    将轮廓按网格(行、列)进行排序。
    假设物体是整齐排列的。
    """
    if not cnts:
        return []

    # 1. 初步按 y 坐标 (top-to-bottom) 排序
    # zip 将轮廓和对应的包围框打包，方便一起排序
    zipped = list(zip(cnts, boundingBoxes))
    zipped.sort(key=lambda b: b[1][1]) # b[1] is box, box[1] is y

    # 2. 分行
    rows = []
    if not zipped:
        return rows
        
    current_row = [zipped[0]]
    ref_y = zipped[0][1][1] # 第一行的参考 y
    ref_h = zipped[0][1][3] # 第一行的参考高度
    
    # 容差：如果 y 坐标差异小于高度的一半，视为同一行
    tolerance = ref_h * 0.5 

    for i in range(1, len(zipped)):
        c, box = zipped[i]
        y = box[1]
        h = box[3]
        
        if abs(y - ref_y) < tolerance:
            current_row.append((c, box))
        else:
            # 结束当前行，开始新的一行
            rows.append(current_row)
            current_row = [(c, box)]
            ref_y = y
            ref_h = h # 更新参考高度
            tolerance = ref_h * 0.5
            
    # 添加最后一行
    if current_row:
        rows.append(current_row)

    # 3. 行内按 x 坐标 (left-to-right) 排序
    sorted_grid = []
    for row in rows:
        # 按 box[0] (x坐标) 排序
        row.sort(key=lambda b: b[1][0])
        sorted_grid.append(row)

    return sorted_grid

def compute_iou(boxA, boxB):
    # box: (x, y, w, h) -> (x, y, x+w, y+h)
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0: return 0

    boxAArea = boxA[2] * boxA[3]
    boxBArea = boxB[2] * boxB[3]

    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

def merge_contours(cnts_edge, boxes_edge, cnts_color, boxes_color):
    """
    合并边缘检测和颜色检测的结果，去除重复。
    优先保留边缘检测的结果（通常形状更准）。
    """
    final_cnts = list(cnts_edge)
    final_boxes = list(boxes_edge)
    
    for i, c_color in enumerate(cnts_color):
        box_color = boxes_color[i]
        is_duplicate = False
        
        for box_edge in boxes_edge:
            if compute_iou(box_color, box_edge) > 0.3: # 如果重叠度超过 30%，认为是同一个
                is_duplicate = True
                break
        
        if not is_duplicate:
            final_cnts.append(c_color)
            final_boxes.append(box_color)
            
    return final_cnts, final_boxes

def detect_contours_by_color(image, min_area):
    """
    基于颜色饱和度 (S通道) 检测轮廓。
    适用于玻璃背景（低饱和度）上的叶片（高饱和度）。
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    s_channel = hsv[:, :, 1]
    
    # 二值化：饱和度大于 40 的区域认为是叶片
    _, binary = cv2.threshold(s_channel, 40, 255, cv2.THRESH_BINARY)
    
    # 形态学操作：闭运算填补叶片内部空洞，开运算去除噪点
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    
    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    valid_cnts = []
    valid_boxes = []
    
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area: continue
            
        (x, y, w, h) = cv2.boundingRect(c)
        aspect_ratio = w / float(h)
        
        # 颜色检测到的通常是叶片本身，形状可能不规则
        # 所以放宽长宽比限制
        if 0.4 <= aspect_ratio <= 2.5:
            valid_cnts.append(c)
            valid_boxes.append((x, y, w, h))
            
    return valid_cnts, valid_boxes

def is_dish_empty(roi, std_threshold=15.0, color_threshold=20.0):
    """
    判断培养皿是否为空（或仅有字迹）。
    结合 灰度纹理 (标准差) 和 颜色饱和度 (Saturation) 进行判断。
    
    策略：
    1. 裁剪中心区域，避开边缘反光。
    2. 使用中值滤波 (Median Blur) 抹除细线条（如字迹）。
    3. 检查两个指标：
       - 灰度标准差 (std_dev): 检测是否有纹理（叶脉、褶皱）。
       - 平均饱和度 (mean_saturation): 检测是否有颜色（绿色/黄褐色）。
    """
    # 裁剪中心 60% 区域
    h, w = roi.shape[:2]
    h_margin = int(h * 0.2)
    w_margin = int(w * 0.2)
    center_roi = roi[h_margin:h-h_margin, w_margin:w-w_margin]
    
    if center_roi.size == 0:
        return True, 0.0, 0.0

    # --- 指标 1: 灰度纹理 (Standard Deviation) ---
    gray = cv2.cvtColor(center_roi, cv2.COLOR_BGR2GRAY)
    try:
        # 强力模糊，抹除字迹
        gray_blurred = cv2.medianBlur(gray, 19)
    except:
        gray_blurred = gray
    std_score = np.std(gray_blurred)

    # --- 指标 2: 颜色饱和度 (Saturation) ---
    # 针对绿色或黄褐色的叶片，其饱和度通常高于背景
    hsv = cv2.cvtColor(center_roi, cv2.COLOR_BGR2HSV)
    s_channel = hsv[:, :, 1] # 提取饱和度通道
    try:
        # 同样模糊 S 通道，防止彩色马克笔字迹干扰
        s_blurred = cv2.medianBlur(s_channel, 19)
    except:
        s_blurred = s_channel
    color_score = np.mean(s_blurred)

    # 综合判断: 只要有一个指标超过阈值，就认为是有东西
    # 只有当 纹理很少 (std低) 且 颜色很淡 (color低) 时，才判定为空
    is_empty = (std_score < std_threshold) and (color_score < color_threshold)
    
    return is_empty, std_score, color_score

def segment_image(image_path, output_dir):
    filename = os.path.basename(image_path)
    name_no_ext, ext = os.path.splitext(filename)
    
    # 尝试提取数字ID，例如 IMG_6843 -> 6843
    img_id = name_no_ext.replace("IMG_", "")

    print(f"正在处理: {filename} ...")
    
    # 读取图像 (支持中文路径)
    # cv2.imread 不支持中文路径，改用 numpy 读取
    try:
        image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"读取失败: {e}")
        image = None

    if image is None:
        print(f"错误: 无法读取图像 {image_path}")
        return

    # 预处理
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (11, 11), 0)
    
    # 边缘检测 (Canny)
    # 降低阈值，以便检测到更弱的边缘
    edged = cv2.Canny(blurred, 20, 100)
    
    # 膨胀操作
    # 增加迭代次数，修复断裂的边缘
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edged = cv2.dilate(edged, kernel, iterations=2)

    # 查找轮廓 (边缘检测)
    cnts_raw, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    img_h, img_w = image.shape[:2]
    min_area = (img_w * img_h) * 0.003
    
    # 筛选边缘检测的轮廓
    cnts_edge = []
    boxes_edge = []
    
    for c in cnts_raw:
        area = cv2.contourArea(c)
        if area < min_area: continue
            
        (x, y, w, h) = cv2.boundingRect(c)
        aspect_ratio = w / float(h)
        
        if 0.5 <= aspect_ratio <= 1.5:
            cnts_edge.append(c)
            boxes_edge.append((x, y, w, h))

    print(f"  [边缘检测] 找到 {len(cnts_edge)} 个目标。")

    # --- 新增: 颜色检测 (辅助) ---
    cnts_color, boxes_color = detect_contours_by_color(image, min_area)
    print(f"  [颜色检测] 找到 {len(cnts_color)} 个目标。")
    
    # --- 合并结果 ---
    valid_cnts, valid_boxes = merge_contours(cnts_edge, boxes_edge, cnts_color, boxes_color)
    print(f"  [合并后] 总计 {len(valid_cnts)} 个目标。")

    if len(valid_cnts) == 0:
        print("  未检测到目标，跳过。")
        return

    # 排序
    grid = sort_contours_grid(valid_cnts, valid_boxes)

    # 准备调试图
    debug_image = image.copy()
    
    # 在调试图上画出原始检测结果 (边缘=绿, 颜色=黄)
    for (x, y, w, h) in boxes_edge:
        cv2.rectangle(debug_image, (x, y), (x + w, y + h), (0, 255, 0), 2) # 绿
    for (x, y, w, h) in boxes_color:
        # 稍微错开一点，防止完全重叠看不见
        cv2.rectangle(debug_image, (x+2, y+2), (x + w-4, y + h-4), (0, 255, 255), 2) # 黄
    
    # 遍历网格并裁剪
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    valid_count = 0
    empty_count = 0
    
    for row_idx, row in enumerate(grid):
        for col_idx, (c, box) in enumerate(row):
            (x, y, w, h) = box
            
            roi = image[y:y+h, x:x+w]

            # 构造文件名: ID_行列.JPG (例如 6843_0103.JPG)
            # 这里的行列号对应物理位置，始终保留，方便溯源
            row_str = f"{row_idx + 1:02d}"
            col_str = f"{col_idx + 1:02d}"
            output_filename = f"{img_id}_{row_str}{col_str}{ext}"
            
            # 判断是否为空（或仅有字）
            # 阈值可调：std_threshold(纹理), color_threshold(颜色)
            is_empty, std_score, color_score = is_dish_empty(roi, std_threshold=15.0, color_threshold=25.0)
            
            score_str = f"S:{std_score:.1f} C:{color_score:.1f}"

            if is_empty:
                # 移入 empty_dishes 目录，不计入有效样本
                empty_dir = os.path.join(output_dir, "empty_dishes")
                if not os.path.exists(empty_dir):
                    os.makedirs(empty_dir)
                
                # 支持中文路径保存
                save_path = os.path.join(empty_dir, output_filename)
                cv2.imencode(ext, roi)[1].tofile(save_path)
                
                # 调试图标记
                cv2.rectangle(debug_image, (x, y), (x + w, y + h), (128, 128, 128), 3)
                cv2.putText(debug_image, "Skip", (x, y + h//2 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (128, 128, 128), 2)
                cv2.putText(debug_image, score_str, (x, y + h//2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 2)
                print(f"    [剔除] 行{row_str}列{col_str}: 空/仅字 ({score_str})")
                empty_count += 1
            else:
                # 正常保存 (支持中文路径)
                # cv2.imwrite 不支持中文路径，改用 cv2.imencode + tofile
                save_path = os.path.join(output_dir, output_filename)
                cv2.imencode(ext, roi)[1].tofile(save_path)
                
                # 调试图标记
                cv2.rectangle(debug_image, (x, y), (x + w, y + h), (0, 255, 0), 3)
                cv2.putText(debug_image, f"{row_str},{col_str}", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
                print(f"    [保留] 行{row_str}列{col_str}: ({score_str})")
                valid_count += 1

    # 保存调试图
    debug_path = os.path.join(output_dir, f"debug_{filename}")
    # 支持中文路径保存
    cv2.imencode(ext, debug_image)[1].tofile(debug_path)
    print(f"  处理完成。保留: {valid_count} 张，剔除: {empty_count} 张。调试图: {debug_path}")

if __name__ == "__main__":
    # 配置路径
    input_dir = r"d:\AAA-WH\segment\origin_data"
    output_dir = r"d:\AAA-WH\segment\output_test" # 输出到新目录
    
    # 获取所有 JPG/jpg 图片
    image_files = glob.glob(os.path.join(input_dir, "*.[jJ][pP][gG]"))
    
    if not image_files:
        print(f"在 {input_dir} 没有找到 .JPG 图片")
    else:
        print(f"找到 {len(image_files)} 张图片，开始处理...")
        for img_path in image_files:
            segment_image(img_path, output_dir)
        print("所有任务完成。")
