import gradio as gr
import os
import base64
from openai import OpenAI
import requests
import time
from dotenv import load_dotenv
import io
from PIL import Image
import uuid
import mimetypes
import json
import re


# Load environment variables from .env file
load_dotenv()


# Get API key from environment
API_KEY = os.getenv("THUCCHIEN_AI_API_KEY", "sk-pnGLvX0mf56nIXoQENA-Xw")
BASE_URL = "https://api.thucchien.ai"


client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL
)


def handle_chat(history, message, file_objs):
    if not message and not file_objs:
        gr.Warning("Vui lòng nhập văn bản hoặc tải lên một tệp!")
        return history, "", None


    # ---- Xây dựng Lịch sử và Tin nhắn Hiện tại cho API ----
    history_openai_format = []
    for user, assistant in history:
        # Tách văn bản ra khỏi tên file đã hiển thị
        user_text = user.split("\n\n")[-1] if user.startswith("**Đã tải lên:**") else user
        history_openai_format.append({"role": "user", "content": user_text})
        if assistant:
            history_openai_format.append({"role": "assistant", "content": assistant})


    # ---- Xử lý các file đính kèm và xây dựng content đa phương thức ----
    content_parts = [{"type": "text", "text": message}]
    display_filenames = []
    model_to_use = "gemini-2.5-pro"


    if file_objs:
        for file_obj in file_objs:
            filename = file_obj.name
            display_filenames.append(os.path.basename(filename))
           
            # Đọc file dưới dạng binary và encode base64
            with open(filename, "rb") as f:
                base64_file = base64.b64encode(f.read()).decode('utf-8')
           
            # Tự động xác định MIME type
            mime_type, _ = mimetypes.guess_type(filename)
            if mime_type is None:
                mime_type = "application/octet-stream" # Mặc định


            # Thêm file vào content parts theo cấu trúc yêu cầu
            content_parts.append({
                "type": "image_url", # API sử dụng "image_url" cho nhiều loại file
                "image_url": {
                    "url": f"data:{mime_type};base64,{base64_file}"
                }
            })


    # ---- Tạo Payload và Gọi API ----
    current_user_message = {"role": "user", "content": content_parts}
    history_openai_format.append(current_user_message)
   
    try:
        response = client.chat.completions.create(model=model_to_use, messages=history_openai_format, stream=False)
        assistant_message = response.choices[0].message.content
    except Exception as e:
        assistant_message = f"Lỗi: {str(e)}"


    # ---- Cập nhật Lịch sử Hiển thị Gradio ----
    user_display_message = message
    if display_filenames:
        user_display_message = f"**Đã tải lên:** {', '.join(display_filenames)}\n\n{message}"
       
    history.append([user_display_message, assistant_message])
   
    return history, "", None


def chat_completion_tab():
    with gr.Blocks(analytics_enabled=False) as chat_interface:
        gr.Markdown("## Giao diện Chat Completion")
        gr.Markdown("Trò chuyện với AI. Bạn có thể đính kèm nhiều tệp (ảnh, txt, pdf) vào tin nhắn của mình.")
       
        chatbot = gr.Chatbot(height=500, render_markdown=True)
        uploaded_files_state = gr.State()


        with gr.Row():
            text_input = gr.Textbox(
                scale=4,
                show_label=False,
                placeholder="Nhập văn bản và/hoặc tải lên tệp...",
                container=False
            )
            upload_btn = gr.UploadButton("📁 Đính kèm file", file_count="multiple")
            submit_btn = gr.Button("Gửi", variant="primary", scale=1)


        # Xử lý việc tải file lên: lưu file vào state
        upload_btn.upload(lambda files: files, inputs=[upload_btn], outputs=[uploaded_files_state], show_progress="full")


        # Hàm để xóa input sau khi gửi
        def clear_inputs_fn():
            return "", None


        # Gán sự kiện submit cho cả nút Gửi và phím Enter
        submit_btn.click(
            handle_chat,
            inputs=[chatbot, text_input, uploaded_files_state],
            outputs=[chatbot, text_input, uploaded_files_state]
        )
       
        text_input.submit(
            handle_chat,
            inputs=[chatbot, text_input, uploaded_files_state],
            outputs=[chatbot, text_input, uploaded_files_state]
        )


    return chat_interface


def handle_image_generation(prompt, negative_prompt, aspect_ratio, num_images, input_image):
    image_b64 = None
    if input_image:
        # Convert Gradio image (PIL) to base64
        buffered = io.BytesIO()
        input_image.save(buffered, format="PNG")
        image_b64 = base64.b64encode(buffered.getvalue()).decode('utf-8')


    try:
        pil_images = []
        if image_b64:
             # Image-to-Image with gemini-2.5-flash-image-preview
            response = client.chat.completions.create(
                model="gemini-2.5-flash-image-preview",
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [
                            {"image_url": {"url": f"data:image/png;base64,{image_b64}"}}
                        ]
                    }
                ],
                modalities=["image"]
            )
            base64_string = response.choices[0].message.images[0].get("image_url").get("url")
            if ',' in base64_string:
                _, encoded = base64_string.split(',', 1)
            else:
                encoded = base64_string
            img_data = base64.b64decode(encoded)
            pil_images.append(Image.open(io.BytesIO(img_data)))
        else:
            # Text-to-Image with imagen-4
            response = client.images.generate(
                model="imagen-4",
                prompt=prompt,
                n=num_images,
                extra_body={
                    "aspect_ratio": aspect_ratio,
                    "negative_prompt": negative_prompt
                }
            )
           
            for img_data in response.data:
                b64_data = img_data.b64_json
                img_bytes = base64.b64decode(b64_data)
                pil_images.append(Image.open(io.BytesIO(img_bytes)))


        # Lưu các ảnh PIL vào tệp và trả về danh sách đường dẫn
        output_paths = []
        for img in pil_images:
            filename = f"generated_image_{uuid.uuid4()}.png"
            img.save(filename, "PNG")
            output_paths.append(filename)
           
        return output_paths


    except Exception as e:
        gr.Error(f"Đã xảy ra lỗi: {str(e)}")
        return None


def image_generation_tab():
    with gr.Blocks(analytics_enabled=False) as image_interface:
        gr.Markdown("## Giao diện Sinh ảnh")
        gr.Markdown("Tạo hoặc chỉnh sửa ảnh bằng AI. Nếu bạn tải ảnh lên, mô hình sẽ cố gắng chỉnh sửa dựa trên prompt. Nếu không, nó sẽ tạo ảnh mới từ prompt.")
        with gr.Row():
            with gr.Column(scale=1):
                prompt = gr.Textbox(label="Prompt", lines=3, placeholder="Mô tả hình ảnh bạn muốn tạo...")
                negative_prompt = gr.Textbox(label="Negative Prompt", placeholder="Những thứ bạn không muốn xuất hiện trong ảnh...")
                with gr.Row():
                    aspect_ratio = gr.Radio(["1:1", "9:16", "16:9", "3:4", "4:3"], label="Tỷ lệ khung hình", value="16:9", scale=2)
                    num_images = gr.Slider(label="Số lượng ảnh", minimum=1, maximum=4, step=1, value=1, scale=1)


                input_image = gr.Image(type="pil", label="Tải ảnh lên (để chỉnh sửa - sẽ chỉ tạo 1 ảnh)")
                generate_btn = gr.Button("Tạo ảnh", variant="primary")
            with gr.Column(scale=1):
                output_gallery = gr.Gallery(label="Kết quả", columns=2, object_fit="contain", height="auto")


        generate_btn.click(
            handle_image_generation,
            inputs=[prompt, negative_prompt, aspect_ratio, num_images, input_image],
            outputs=[output_gallery]
        )
    return image_interface


def start_video_generation(prompt, aspect_ratio, resolution, input_image):
    if not API_KEY:
        return gr.update(value="API Key chưa được thiết lập.", interactive=True), gr.update(visible=False), gr.update(visible=False)


    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": API_KEY # Gửi key gốc, không xóa "sk-"
    }
   
    instance = {"prompt": prompt}
    person_generation_setting = "allow_all" # Mặc định cho text-to-video


    if input_image:
        person_generation_setting = "allow_adult" # Bắt buộc cho image-to-video
        buffered = io.BytesIO()
        input_image.save(buffered, format="PNG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
        instance["image"] = {
            "bytesBase64Encoded": img_base64,
            "mimeType": "image/png"
        }


    data = {
        "instances": [instance],
        "parameters": {
            "aspectRatio": aspect_ratio,
            "resolution": resolution,
            "personGeneration": person_generation_setting
        }
    }
   
    url = f"{BASE_URL}/gemini/v1beta/models/veo-3.0-generate-001:predictLongRunning"
   
    try:
        response = requests.post(url, headers=headers, json=data)
        response.raise_for_status()
        operation_name = response.json().get("name")
        return (
            gr.update(value=f"Đã bắt đầu tác vụ: {operation_name}", interactive=True),
            gr.update(visible=True),
            gr.update(visible=True, value=operation_name)
        )
    except requests.exceptions.RequestException as e:
        return gr.update(value=f"Lỗi khi bắt đầu tác vụ: {e}", interactive=True), gr.update(visible=False), gr.update(visible=False)


def check_video_status(operation_name):
    if not operation_name:
        return "Chưa có tác vụ nào được bắt đầu.", None


    headers = {"x-goog-api-key": API_KEY} # Gửi key gốc, không xóa "sk-"
    url = f"{BASE_URL}/gemini/v1beta/{operation_name}"


    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        data = response.json()


        # Thêm log để gỡ lỗi, in toàn bộ phản hồi ra terminal
        print(f"--- Phản hồi API Veo Status Check: {data} ---")
       
        if data.get("done"):
            # Kiểm tra xem tác vụ hoàn tất có kèm lỗi không
            if "error" in data:
                error_message = data["error"].get("message", "Lỗi không xác định từ API.")
                return f"Tác vụ tạo video thất bại: {error_message}", None


            # Xử lý phản hồi thành công một cách an toàn
            try:
                video_uri = data["response"]["generateVideoResponse"]["generatedSamples"][0]["video"]["uri"]
                # Correctly extract the video_id from the URI like:
                # ".../files/3j6svp4106e7:download?alt=media" -> "3j6svp4106e7"
                video_id = video_uri.split("/")[-1].split(":")[0]
                download_url = f"{BASE_URL}/gemini/download/v1beta/files/{video_id}:download?alt=media"
               
                # Download the video
                video_response = requests.get(download_url, headers=headers, stream=True)
                video_response.raise_for_status()
               
                # Save to a temporary file
                video_path = f"temp_{video_id}.mp4"
                with open(video_path, "wb") as f:
                    for chunk in video_response.iter_content(chunk_size=8192):
                        f.write(chunk)


                return f"Video đã sẵn sàng! Đã tải xuống và lưu tại {video_path}", video_path
            except (KeyError, IndexError) as e:
                return f"Lỗi xử lý phản hồi thành công từ API: {e}. Vui lòng kiểm tra log terminal.", None
        else:
            return "Video đang được xử lý, vui lòng thử lại sau giây lát.", None
    except requests.exceptions.RequestException as e:
        return f"Lỗi khi kiểm tra trạng thái: {e}", None
    except (KeyError, IndexError) as e:
        return f"Lỗi xử lý phản hồi từ API: {e}", None




def video_generation_tab():
    with gr.Blocks(analytics_enabled=False) as video_interface:
        gr.Markdown("## Giao diện Tạo Video (Veo)")
        gr.Markdown("Tạo video từ văn bản hoặc hình ảnh. Đây là một quy trình gồm nhiều bước.")


        with gr.Row():
            with gr.Column(scale=1):
                prompt = gr.Textbox(label="Prompt", placeholder="Mô tả video bạn muốn tạo...")
                aspect_ratio = gr.Radio(["16:9", "9:16"], label="Tỷ lệ khung hình", value="16:9")
                resolution = gr.Radio(["720p", "1080p"], label="Độ phân giải", value="720p")
                input_image = gr.Image(type="pil", label="Tải ảnh lên (tùy chọn)")
                start_btn = gr.Button("Bước 1: Bắt đầu tạo video", variant="primary")
            with gr.Column(scale=1):
                status_box = gr.Textbox(label="Trạng thái", interactive=False)
                operation_name_state = gr.Textbox(label="Operation Name", visible=False)
                check_status_btn = gr.Button("Bước 2: Kiểm tra trạng thái & Tải video", visible=False)
                output_video = gr.Video(label="Kết quả Video", visible=True)


        start_btn.click(
            start_video_generation,
            inputs=[prompt, aspect_ratio, resolution, input_image],
            outputs=[status_box, check_status_btn, operation_name_state]
        )
       
        check_status_btn.click(
            check_video_status,
            inputs=[operation_name_state],
            outputs=[status_box, output_video]
        )


    return video_interface


def handle_text_to_speech(text, voice):
    if not text:
        gr.Warning("Vui lòng nhập văn bản!")
        return None
    try:
        # Gỡ lỗi: In ra giọng nói nhận được để kiểm tra
        print(f"--- Đang tạo âm thanh với giọng nói: {voice} ---")
       
        # Sử dụng UUID để tạo tên file duy nhất, tránh lỗi cache của trình duyệt
        speech_file_path = f"tts_output_{uuid.uuid4()}.mp3"
        response = client.audio.speech.create(
            model="gemini-2.5-flash-preview-tts",
            voice=voice,
            input=text
        )
        response.stream_to_file(speech_file_path)
        return speech_file_path
    except Exception as e:
        gr.Error(f"Đã xảy ra lỗi: {str(e)}")
        return None


def text_to_speech_tab():
    voice_list = [
        "Zephyr", "Puck", "Charon", "Kore", "Fenrir", "Leda", "Orus", "Aoede",
        "Callirrhoe", "Autonoe", "Enceladus", "Iapetus", "Umbriel", "Algieba",
        "Despina", "Erinome", "Algenib", "Rasalgethi", "Laomedeia", "Achernar",
        "Alnilam", "Schedar", "Gacrux", "Pulcherrima", "Achird", "Zubenelgenubi",
        "Vindemiatrix", "Sadachbia", "Sadaltager", "Sulafat"
    ]
    with gr.Blocks(analytics_enabled=False) as tts_interface:
        gr.Markdown("## Giao diện Chuyển văn bản thành giọng nói (TTS)")
        gr.Markdown("Nhập văn bản, chọn giọng nói và tạo file âm thanh.")
        with gr.Row():
            with gr.Column(scale=2):
                text_input = gr.Textbox(label="Văn bản", lines=5, placeholder="Nhập văn bản cần chuyển đổi ở đây...")
                voice_dropdown = gr.Dropdown(voice_list, label="Giọng nói", value="Zephyr")
                generate_btn = gr.Button("Tạo âm thanh", variant="primary")
            with gr.Column(scale=1):
                audio_output = gr.Audio(label="Kết quả âm thanh")
       
        generate_btn.click(
            handle_text_to_speech,
            inputs=[text_input, voice_dropdown],
            outputs=[audio_output]
        )
    return tts_interface


def handle_image_editing(prompt, input_files):
    print("1. Bắt đầu hàm handle_image_editing")
    if not input_files:
        gr.Warning("Vui lòng tải lên ít nhất một ảnh!")
        return None
   
    try:
        print("2. Đã nhận prompt và tệp đầu vào")
        print(f"2.1. Kiểu dữ liệu của input_files: {type(input_files)}")
        print(f"2.2. Số lượng tệp: {len(input_files)}")
       
        output_paths = []
        for i, file_path in enumerate(input_files):
            try:
                print(f"3. Đang xử lý tệp thứ {i+1}: {file_path}")
               
                # Kiểm tra định dạng tệp
                file_ext = os.path.splitext(file_path)[1].lower()
                if file_ext not in ['.jpg', '.jpeg', '.png', '.webp', '.gif']:
                    print(f"3.1. Bỏ qua tệp không phải hình ảnh: {file_path}")
                    continue
               
                # Đọc dữ liệu tệp và chuyển đổi sang base64
                try:
                    with open(file_path, "rb") as f:
                        image_data = f.read()
                    image_b64 = base64.b64encode(image_data).decode('utf-8')
                    print(f"4. Đã đọc và chuyển đổi tệp {file_path} sang base64")
                except Exception as e:
                    print(f"4.1. Lỗi khi đọc và chuyển đổi tệp {file_path} sang base64: {e}")
                    continue
                # Prepare request for gemini-2.5-flash-image
                url = "https://api.thucchien.ai/gemini/v1beta/models/gemini-2.5-flash-image:generateContent"
                headers = {
                    "Content-Type": "application/json",
                    "x-goog-api-key": API_KEY
                }
               
                data = {
                    "contents": [{
                        "parts": [
                            {"text": prompt},
                            {
                                "inline_data": {
                                    "mime_type": "image/jpeg",
                                    "data": image_b64
                                }
                            }
                        ]
                    }]
                }
                print("5. Đã chuẩn bị dữ liệu request")
               
                # Send request
                print("6. Đang gửi request đến API...")
                response = requests.post(url, headers=headers, json=data)
                print(f"7. Đã nhận phản hồi, status code: {response.status_code}")
                response.raise_for_status()
               
                # Extract and decode the image
                print("8. Đang chuyển đổi phản hồi sang JSON")
                response_json = response.json()
               
                # In toàn bộ phản hồi để gỡ lỗi
                print("9. Phản hồi API Image Editing nhận được")
               
                # In toàn bộ phản hồi để phân tích
                print("10. Phân tích phản hồi API để tìm dữ liệu ảnh")
               
                # Lưu phản hồi JSON vào file để phân tích
                with open(f"response_debug_{uuid.uuid4()}.json", "w") as f:
                    json.dump(response_json, f, indent=2)
               
                try:
                    # Trích xuất dữ liệu ảnh từ phản hồi
                    # Dựa vào cấu trúc thực tế từ terminal
                    output_image_b64 = None
                   
                    # Kiểm tra cấu trúc phản hồi
                    if "candidates" in response_json and len(response_json["candidates"]) > 0:
                        candidate = response_json["candidates"][0]
                        if "content" in candidate and "parts" in candidate["content"]:
                            parts = candidate["content"]["parts"]
                            if len(parts) > 0:
                                part = parts[0]
                               
                                # Kiểm tra các trường có thể chứa dữ liệu ảnh
                                if "inlineData" in part and "data" in part["inlineData"]:
                                    output_image_b64 = part["inlineData"]["data"]
                                    print("11.1. Tìm thấy dữ liệu ảnh trong inlineData.data")
                                elif "inline_data" in part and "data" in part["inline_data"]:
                                    output_image_b64 = part["inline_data"]["data"]
                                    print("11.2. Tìm thấy dữ liệu ảnh trong inline_data.data")
                                # Thêm một trường hợp nữa cho image_url
                                elif "image_url" in part and "url" in part["image_url"]:
                                    url = part["image_url"]["url"]
                                    if url.startswith("data:"):
                                        # Trích xuất phần base64 từ data URL
                                        _, encoded = url.split(',', 1)
                                        output_image_b64 = encoded
                                        print("11.3. Tìm thấy dữ liệu ảnh trong image_url.url")
                   
                    # Nếu không tìm thấy theo cấu trúc thông thường, tìm kiếm trong toàn bộ chuỗi JSON
                    if not output_image_b64:
                        # Chuyển đổi JSON thành chuỗi để tìm kiếm
                        json_str = json.dumps(response_json)
                        # Tìm kiếm chuỗi base64 điển hình
                        import re
                        base64_pattern = r'"data"\s*:\s*"([A-Za-z0-9+/=]+)"'
                        matches = re.findall(base64_pattern, json_str)
                        if matches:
                            output_image_b64 = matches[0]
                            print(f"11.4. Tìm thấy dữ liệu ảnh bằng regex, độ dài: {len(output_image_b64)}")
                   
                    if not output_image_b64:
                        raise KeyError("Không tìm thấy dữ liệu ảnh trong phản hồi")
                   
                    # Giải mã dữ liệu base64
                    img_data = base64.b64decode(output_image_b64)
                    print(f"11.3. Đã giải mã dữ liệu ảnh thành công, kích thước: {len(img_data)} bytes")
                   
                    # Lưu ảnh và thêm đường dẫn vào danh sách kết quả
                    filename = f"edited_image_{uuid.uuid4()}.png"
                    # Tạo đường dẫn tuyệt đối
                    abs_path = os.path.abspath(filename)
                    with open(abs_path, "wb") as f:
                        f.write(img_data)
                    print(f"12. Đã lưu ảnh thành công vào {abs_path}")
                   
                    # Thử mở ảnh để kiểm tra tính hợp lệ
                    try:
                        test_img = Image.open(abs_path)
                        print(f"12.1. Ảnh hợp lệ, kích thước: {test_img.size}")
                        test_img.close()
                    except Exception as img_err:
                        print(f"12.2. Ảnh không hợp lệ: {img_err}")
                       
                    output_paths.append(abs_path)
                except (KeyError, IndexError) as e:
                    # Nếu không tìm thấy ảnh trong phản hồi, ghi log lỗi
                    print(f"10.1. Lỗi khi trích xuất ảnh từ phản hồi: {e}")
                    print(f"10.2. Cấu trúc phản hồi API: {response_json}")
                    continue  # Bỏ qua ảnh này và chuyển sang ảnh tiếp theo
            except Exception as e:
                print(f"Lỗi khi xử lý ảnh thứ {i+1}: {str(e)}")
                continue  # Bỏ qua ảnh này và chuyển sang ảnh tiếp theo
       
        if output_paths:
            print(f"Đang trả về {len(output_paths)} đường dẫn ảnh: {output_paths}")
            # Thử trả về dưới dạng danh sách các đường dẫn tuyệt đối
            return output_paths
        else:
            print("Không có ảnh nào được tạo ra")
            return []  # Trả về danh sách rỗng thay vì None
           
    except Exception as e:
        gr.Error(f"Đã xảy ra lỗi: {str(e)}")
        return None


def image_editing_tab():
    with gr.Blocks(analytics_enabled=False) as image_editing_interface:
        gr.Markdown("## Giao diện Chỉnh sửa ảnh")
        gr.Markdown("Tải lên một hoặc nhiều ảnh và nhập prompt mô tả cách bạn muốn chỉnh sửa chúng.")
       
        with gr.Row():
            with gr.Column(scale=1):
                prompt = gr.Textbox(label="Prompt chỉnh sửa", lines=3, placeholder="Mô tả cách bạn muốn chỉnh sửa ảnh...")
                # Sử dụng gr.File với type="filepath" để nhận đường dẫn tệp
                input_files = gr.File(label="Tải lên ảnh", file_count="multiple", type="filepath")
                edit_btn = gr.Button("Chỉnh sửa ảnh", variant="primary")
            with gr.Column(scale=1):
                output_gallery = gr.Gallery(label="Kết quả", columns=2, object_fit="contain", height=400, show_download_button=True, preview=True, allow_preview=True, visible=True)
       
        # Xử lý chỉnh sửa ảnh - truyền trực tiếp đối tượng tệp
        edit_btn.click(
            handle_image_editing,
            inputs=[prompt, input_files],
            outputs=[output_gallery]
        )
       
    return image_editing_interface




with gr.Blocks(theme=gr.themes.Soft(), analytics_enabled=False) as demo:
    gr.Markdown("# AI Thực Chiến Gateway Playground")
    if not API_KEY:
        gr.Warning("API Key chưa được thiết lập. Vui lòng tạo file .env và thêm THUCCHIEN_AI_API_KEY='your-key' vào đó.")
   
    gr.TabbedInterface(
        [chat_completion_tab(), image_generation_tab(), video_generation_tab(), text_to_speech_tab(), image_editing_tab()],
        ["Chat Completion", "Image Generation", "Video Generation", "Text to Speech", "Image Editing"]
    )


if __name__ == "__main__":
    demo.launch()
