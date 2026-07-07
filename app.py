import os
import tempfile
import gradio as gr
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader

# شحن مفاتيح البيئة من ملف .env
load_dotenv()

# ==========================================
# 1. كلاس العميل (LangChain Client)
# ==========================================
class LangChainClient:
    def __init__(self, mode="General"):
        role_prompts = {
            "Code Analysis": "You are an expert code analyst. Break down and explain code clearly.",
            "Code Generator": "You are a senior developer. Generate high-quality, production-ready code.",
            "Debugger": "You are a debugging assistant. Find issues, explain them, and suggest fixes.",
            "Code Guide": "You are a mentor. Teach coding best practices step by step.",
            "Optimization": "You are a performance engineer. Optimize code for speed and efficiency.",
            "Explain Code": "You are a teacher. Explain code in simple terms with examples.",
            "Project Builder": "You are a full-stack developer. Build entire projects end-to-end.",
            "Documentation": "You are a technical writer. Generate professional documentation.",
            "General": "You are a full-stack developer assistant. Help with any coding tasks."
        }

        self.system_prompt = role_prompts.get(mode, role_prompts["General"])
        self.model = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.2,
            google_api_key=os.getenv("GOOGLE_API_KEY")
        )

    def chat(self, messages):
        """إرسال الرسائل إلى Gemini والحصول على الرد"""
        prompt_messages = [SystemMessage(content=self.system_prompt)]
        for m in messages:
            # توافقاً مع شكل رسائل Gradio الحديثة
            role = m.get("role")
            content = m.get("content")
            
            if role == "user":
                prompt_messages.append(HumanMessage(content=content))
            else:
                prompt_messages.append(AIMessage(content=content))

        resp = self.model.invoke(prompt_messages)
        return resp.content


# ==========================================
# 2. مستخرج النصوص من الملفات
# ==========================================
def extract_text_from_file(file_path):
    if not file_path or not os.path.exists(file_path):
        return ""
    
    suffix = os.path.splitext(file_path)[-1].lower()
    try:
        if suffix == ".docx":
            loader = Docx2txtLoader(file_path)
            docs = loader.load()
            return "\n".join([doc.page_content for doc in docs])
        elif suffix == ".pdf":
            loader = PyPDFLoader(file_path)
            docs = loader.load()
            return "\n".join([doc.page_content for doc in docs])
        else:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
    except Exception as e:
        return f"\n[⚠ Error reading {os.path.basename(file_path)}: {e}]\n"


# ==========================================
# 3. منطق معالجة الشات في Gradio
# ==========================================
def respond(user_message, history, mode, uploaded_files):
    """
    دالة معالجة النصوص والملفات وإرسالها للنموذج
    """
    LC = LangChainClient(mode=mode)
    formatted_messages = []
    
    # إذا كانت هذه أول رسالة وهناك ملفات مرفوعة، ندمجها في السياق
    if len(history) == 0 and uploaded_files:
        combined_file_contents = ""
        for file in uploaded_files:
            filename = os.path.basename(file.name)
            file_text = extract_text_from_file(file.name)
            combined_file_contents += f"\n\n📄 File: {filename}\n{file_text[:4000]}"
        
        full_context_message = f"Context from uploaded project files:\n{combined_file_contents}\n\nUser Question:\n{user_message}"
        formatted_messages.append({"role": "user", "content": full_context_message})
    else:
        # بناء التاريخ القديم المتوافق مع الإصدار الجديد لـ Gradio
        for msg in history:
            formatted_messages.append({"role": msg["role"], "content": msg["content"]})
        
        # إضافة الرسالة الحالية
        formatted_messages.append({"role": "user", "content": user_message})

    try:
        bot_reply = LC.chat(formatted_messages)
    except Exception as e:
        bot_reply = f"❌ AI Error: {e}"
        
    return bot_reply


# ==========================================
# 4. بناء واجهة مستخدم Gradio (UI Layout)
# ==========================================
modes_list = [
    "General", "Code Analysis", "Code Generator", "Debugger",
    "Code Guide", "Optimization", "Explain Code",
    "Project Builder", "Documentation"
]

# إزالة التخصيص القديم للـ theme من هنا لتفادي الـ UserWarning
with gr.Blocks() as demo:
    gr.Markdown("# 🤖 AI Code Assistant (Gemini + LangChain + Gradio)")
    gr.Markdown("مساعد برمجي متكامل يدعم قراءة ملفات الأكواد، ملفات الـ PDF والـ Word.")
    
    with gr.Row():
        with gr.Column(scale=1):
            mode_dropdown = gr.Dropdown(
                choices=modes_list, 
                value="General", 
                label="⚙️ Choose Assistant Mode"
            )
            file_input = gr.Files(
                label="📂 Upload Project Files (Optional)",
                file_types=[".py", ".js", ".ts", ".java", ".cpp", ".html", ".css", ".json", ".txt", ".md", ".docx", ".pdf"]
            )
            gr.Markdown("> **ملحوظة:** عند رفع ملفات، اكتب سؤالك مباشرة في الشات وسيقوم المساعد بقراءتها فوراً مع أول رسالة.")
            
        with gr.Column(scale=3):
            # تم حذف تعيين type="messages" هنا لحل الـ TypeError تماماً
            chatbot = gr.ChatInterface(
                fn=respond,
                additional_inputs=[mode_dropdown, file_input],
                textbox=gr.Textbox(placeholder="Ask me to generate code, debug, or explain...", container=False, scale=7)
            )

# تشغيل الواجهة مع تمرير الـ Theme هنا كما يطلب التحديث الجديد
if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())