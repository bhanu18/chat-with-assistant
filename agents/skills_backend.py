"""Read-only access to the procedures shipped with the bot."""

from deepagents.backends import FilesystemBackend
from deepagents.backends.protocol import DeleteResult, EditResult, FileUploadResponse, WriteResult


class ReadOnlySkillsBackend(FilesystemBackend):
    """Keep the filesystem read APIs, but reject every mutation API."""

    def write(self, file_path: str, content: str) -> WriteResult:
        return WriteResult(error="Shared skills are read-only.")

    def edit(self, file_path: str, old_string: str, new_string: str,
             replace_all: bool = False) -> EditResult:
        return EditResult(error="Shared skills are read-only.")

    def delete(self, file_path: str) -> DeleteResult:
        return DeleteResult(error="Shared skills are read-only.")

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return [FileUploadResponse(path=path, error="permission_denied") for path, _ in files]

    async def awrite(self, file_path: str, content: str) -> WriteResult:
        return self.write(file_path, content)

    async def aedit(self, file_path: str, old_string: str, new_string: str,
                    replace_all: bool = False) -> EditResult:
        return self.edit(file_path, old_string, new_string, replace_all)

    async def adelete(self, file_path: str) -> DeleteResult:
        return self.delete(file_path)

    async def aupload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return self.upload_files(files)
